package execution

import (
	"context"
	"net/http"
	"sync/atomic"
	"testing"
	"time"
)

func TestIsGeminiThrottledTarget(t *testing.T) {
	tests := []struct {
		name     string
		spec     AttemptSpec
		expected bool
	}{
		{
			name:     "gemini channel native route",
			spec:     AttemptSpec{ChannelID: "gemini", Path: "/v1beta/models/gemini-pro:generateContent"},
			expected: true,
		},
		{
			name:     "gemini channel converted route",
			spec:     AttemptSpec{ChannelID: "gemini", Path: "/v1/chat/completions"},
			expected: true,
		},
		{
			name:     "gemini channel case insensitive",
			spec:     AttemptSpec{ChannelID: "Gemini", Path: "/v1beta/models/gemini-pro:generateContent"},
			expected: true,
		},
		{
			name:     "gemini openai compatible surface excluded",
			spec:     AttemptSpec{ChannelID: "gemini", Path: "/v1beta/openai/chat/completions"},
			expected: false,
		},
		{
			name:     "openai channel excluded",
			spec:     AttemptSpec{ChannelID: "openai", Path: "/v1/chat/completions"},
			expected: false,
		},
		{
			name:     "claude channel excluded",
			spec:     AttemptSpec{ChannelID: "claude", Path: "/v1/messages"},
			expected: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			actual := isGeminiThrottledTarget(tc.spec)
			if actual != tc.expected {
				t.Fatalf("expected isGeminiThrottledTarget = %v, got %v", tc.expected, actual)
			}
		})
	}
}

func TestIsResourceExhausted(t *testing.T) {
	tests := []struct {
		name       string
		statusCode int
		body       []byte
		evidence   *ErrorEvidence
		expected   bool
	}{
		{
			name:       "exact 429 with matching body",
			statusCode: http.StatusTooManyRequests,
			body:       []byte(`{"error":{"message":"Resource has been exhausted (e.g. check quota)."}}`),
			expected:   true,
		},
		{
			name:       "exact 429 with matching error summary",
			statusCode: 0,
			evidence: &ErrorEvidence{
				StatusCode: http.StatusTooManyRequests,
				Summary:    "upstream error: Resource has been exhausted (e.g. check quota).",
			},
			expected: true,
		},
		{
			name:       "429 other rate limit message is ignored",
			statusCode: http.StatusTooManyRequests,
			body:       []byte(`{"error":{"message":"rate limit exceeded"}}`),
			expected:   false,
		},
		{
			name:       "429 without matching summary is ignored",
			statusCode: 0,
			evidence: &ErrorEvidence{
				StatusCode: http.StatusTooManyRequests,
				Summary:    "upstream rate limit exceeded",
			},
			expected: false,
		},
		{
			name:       "200 ok with body is ignored",
			statusCode: http.StatusOK,
			body:       []byte(`Resource has been exhausted (e.g. check quota).`),
			expected:   false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			actual := isResourceExhausted(tc.statusCode, tc.body, tc.evidence)
			if actual != tc.expected {
				t.Fatalf("expected isResourceExhausted = %v, got %v", tc.expected, actual)
			}
		})
	}
}

func TestGeminiProactiveRateLimiting(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	var sleepCalled bool
	var sleepDuration time.Duration

	state := newGeminiRateLimitState()
	state.nowFunc = func() time.Time { return currentTime }
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		sleepCalled = true
		sleepDuration = d
		currentTime = currentTime.Add(d)
		return nil
	}

	// First 20 requests must not sleep
	for i := 1; i <= GeminiProactiveLimit; i++ {
		release, err := state.beforeSend(context.Background())
		if err != nil {
			t.Fatalf("request %d failed: %v", i, err)
		}
		if sleepCalled {
			t.Fatalf("request %d slept unexpectedly", i)
		}
		release(http.StatusOK, false)
	}

	// 21st request must trigger sleep
	sleepCalled = false
	release, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("21st request failed: %v", err)
	}
	if !sleepCalled {
		t.Fatalf("21st request did not sleep")
	}
	if sleepDuration < 5*time.Minute {
		t.Fatalf("sleep duration %v was less than 5 minutes", sleepDuration)
	}
	release(http.StatusOK, false)

	// After sleep, window was reset and next request should proceed without sleep
	sleepCalled = false
	release2, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("request after reset failed: %v", err)
	}
	if sleepCalled {
		t.Fatalf("request after reset slept unexpectedly")
	}
	release2(http.StatusOK, false)
}

func TestGeminiReactiveThrottling(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	var sleepCalled bool
	var sleepDuration time.Duration

	state := newGeminiRateLimitState()
	state.nowFunc = func() time.Time { return currentTime }
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		sleepCalled = true
		sleepDuration = d
		currentTime = currentTime.Add(d)
		return nil
	}

	// Send 1st request which hits 429 Resource Exhausted
	release, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("first request failed: %v", err)
	}
	release(http.StatusTooManyRequests, true)

	// 2nd request must sleep because throttled = true
	sleepCalled = false
	release2, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("second request failed: %v", err)
	}
	if !sleepCalled {
		t.Fatalf("second request did not sleep after 429 exhaustion")
	}
	if sleepDuration < 5*time.Minute {
		t.Fatalf("sleep duration %v was less than 5 minutes", sleepDuration)
	}
	release2(http.StatusOK, false)
}

func TestGeminiNetworkErrorRollback(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	state := newGeminiRateLimitState()
	state.nowFunc = func() time.Time { return currentTime }

	// Send 19 requests successfully
	for i := 1; i <= GeminiProactiveLimit-1; i++ {
		release, err := state.beforeSend(context.Background())
		if err != nil {
			t.Fatalf("request %d failed: %v", i, err)
		}
		release(http.StatusOK, false)
	}

	// 20th request fails with network error (statusCode = 0)
	release, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("20th request failed: %v", err)
	}
	release(0, false)

	// Count should have rolled back to 19, so another request should NOT trigger throttling
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		t.Fatalf("should not sleep when count is 19")
		return nil
	}
	releaseNext, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("next request failed: %v", err)
	}
	releaseNext(http.StatusOK, false)
}

func TestGeminiContextCancellation(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	state := newGeminiRateLimitState()
	state.nowFunc = func() time.Time { return currentTime }
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		return ctx.Err()
	}

	// Fill quota
	for i := 1; i <= GeminiProactiveLimit; i++ {
		release, err := state.beforeSend(context.Background())
		if err != nil {
			t.Fatalf("request %d failed: %v", i, err)
		}
		release(http.StatusOK, false)
	}

	// Next request with canceled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := state.beforeSend(ctx)
	if err == nil {
		t.Fatalf("expected context error, got nil")
	}
}

func TestGeminiChannelWideSharingAcrossKeys(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	registry := NewGeminiThrottleRegistry()

	specKey1 := AttemptSpec{
		ChannelID:  "gemini",
		Credential: NewCredentialSnapshot(1, 1, 1, []byte("key-1")),
	}
	specKey2 := AttemptSpec{
		ChannelID:  "gemini",
		Credential: NewCredentialSnapshot(2, 1, 1, []byte("key-2")),
	}

	state1 := registry.getState(specKey1)
	state2 := registry.getState(specKey2)

	if state1 != state2 {
		t.Fatalf("all credentials in the gemini channel must share the same rate limit state")
	}

	var sleepCalled bool
	state1.nowFunc = func() time.Time { return currentTime }
	state1.sleepFunc = func(ctx context.Context, d time.Duration) error {
		sleepCalled = true
		currentTime = currentTime.Add(d)
		return nil
	}

	// Key 1 sends 10 requests
	for i := 1; i <= 10; i++ {
		release, err := state1.beforeSend(context.Background())
		if err != nil {
			t.Fatalf("key1 request %d failed: %v", i, err)
		}
		release(http.StatusOK, false)
	}

	// Key 2 sends 10 requests (reaching 20 total for the channel)
	for i := 1; i <= 10; i++ {
		release, err := state2.beforeSend(context.Background())
		if err != nil {
			t.Fatalf("key2 request %d failed: %v", i, err)
		}
		release(http.StatusOK, false)
	}

	// 21st request from Key 1 or Key 2 must sleep
	sleepCalled = false
	releaseNext, err := state1.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("21st request failed: %v", err)
	}
	if !sleepCalled {
		t.Fatalf("21st request across keys should have paused")
	}
	releaseNext(http.StatusOK, false)
}

type fakeExecutor struct {
	unaryCallCount  atomic.Int32
	streamCallCount atomic.Int32
	unaryFunc       func(context.Context, AttemptSpec) AttemptResult
	streamFunc      func(context.Context, AttemptSpec, StreamSink) StreamResult
}

func (f *fakeExecutor) Execute(ctx context.Context, spec AttemptSpec) AttemptResult {
	f.unaryCallCount.Add(1)
	if f.unaryFunc != nil {
		return f.unaryFunc(ctx, spec)
	}
	return AttemptResult{
		DispatchState:   DispatchMaybeSent,
		ResponseStarted: true,
		StatusCode:      http.StatusOK,
		Body:            []byte(`{"success":true}`),
	}
}

func (f *fakeExecutor) ExecuteStream(ctx context.Context, spec AttemptSpec, sink StreamSink) StreamResult {
	f.streamCallCount.Add(1)
	if f.streamFunc != nil {
		return f.streamFunc(ctx, spec, sink)
	}
	if sink != nil {
		_ = sink(StreamEvent{Kind: StreamEventReady, StatusCode: http.StatusOK})
		_ = sink(StreamEvent{Kind: StreamEventData, Data: []byte("data: chunk\n\n")})
	}
	return StreamResult{
		DispatchState:   DispatchMaybeSent,
		ResponseStarted: true,
		StatusCode:      http.StatusOK,
	}
}

func TestGeminiThrottledExecutor(t *testing.T) {
	fake := &fakeExecutor{}
	executor := NewGeminiThrottledExecutor(fake)

	// Non-Gemini attempt
	nonGeminiSpec := AttemptSpec{
		ChannelID:  "openai",
		Credential: NewCredentialSnapshot(1, 1, 1, []byte("key-1")),
	}
	result := executor.Execute(context.Background(), nonGeminiSpec)
	if result.StatusCode != http.StatusOK {
		t.Fatalf("expected status 200, got %d", result.StatusCode)
	}
	if fake.unaryCallCount.Load() != 1 {
		t.Fatalf("expected 1 unary call, got %d", fake.unaryCallCount.Load())
	}

	// Gemini attempt
	geminiSpec := AttemptSpec{
		ChannelID:  "gemini",
		Credential: NewCredentialSnapshot(1, 1, 1, []byte("gemini-key")),
	}
	result = executor.Execute(context.Background(), geminiSpec)
	if result.StatusCode != http.StatusOK {
		t.Fatalf("expected status 200, got %d", result.StatusCode)
	}
	if fake.unaryCallCount.Load() != 2 {
		t.Fatalf("expected 2 unary calls, got %d", fake.unaryCallCount.Load())
	}

	// Gemini streaming attempt
	streamResult := executor.ExecuteStream(context.Background(), geminiSpec, func(event StreamEvent) error {
		return nil
	})
	if streamResult.StatusCode != http.StatusOK {
		t.Fatalf("expected stream status 200, got %d", streamResult.StatusCode)
	}
	if fake.streamCallCount.Load() != 1 {
		t.Fatalf("expected 1 stream call, got %d", fake.streamCallCount.Load())
	}
}

func TestGeminiModelHighDemandPauseAndRetry(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	var sleepCalled atomic.Bool
	var sleptDuration atomic.Int64

	fake := &fakeExecutor{}
	var callCount atomic.Int32
	fake.unaryFunc = func(ctx context.Context, spec AttemptSpec) AttemptResult {
		n := callCount.Add(1)
		if n == 1 {
			return AttemptResult{
				DispatchState: DispatchMaybeSent,
				StatusCode:    http.StatusServiceUnavailable,
				Body:          []byte(`{"error":{"code":503,"message":"This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."}}`),
			}
		}
		return AttemptResult{
			DispatchState: DispatchMaybeSent,
			StatusCode:    http.StatusOK,
			Body:          []byte(`{"success":true}`),
		}
	}

	executor := NewGeminiThrottledExecutor(fake)
	spec := AttemptSpec{
		ChannelID:     "gemini",
		UpstreamModel: "gemini-flash-latest",
		Credential:    NewCredentialSnapshot(1, 1, 1, []byte("key-1")),
	}

	state := executor.registry.getState(spec)
	state.nowFunc = func() time.Time { return currentTime }
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		sleepCalled.Store(true)
		sleptDuration.Store(int64(d))
		currentTime = currentTime.Add(d)
		return nil
	}

	result := executor.Execute(context.Background(), spec)
	if result.StatusCode != http.StatusOK {
		t.Fatalf("expected status 200 after retry, got %d", result.StatusCode)
	}
	if callCount.Load() != 2 {
		t.Fatalf("expected 2 calls (first 503, retry 200), got %d", callCount.Load())
	}
	if !sleepCalled.Load() {
		t.Fatalf("expected pause sleep before retry")
	}
	if time.Duration(sleptDuration.Load()) < 20*time.Second {
		t.Fatalf("expected at least 20s pause, got %v", time.Duration(sleptDuration.Load()))
	}
}

func TestGeminiModelHighDemandDifferentModelNotPaused(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

	fake := &fakeExecutor{}
	fake.unaryFunc = func(ctx context.Context, spec AttemptSpec) AttemptResult {
		if spec.UpstreamModel == "model-overloaded" {
			return AttemptResult{
				DispatchState: DispatchMaybeSent,
				StatusCode:    http.StatusServiceUnavailable,
				Body:          []byte(`{"error":{"code":503,"message":"This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."}}`),
			}
		}
		return AttemptResult{
			DispatchState: DispatchMaybeSent,
			StatusCode:    http.StatusOK,
			Body:          []byte(`{"success":true}`),
		}
	}

	executor := NewGeminiThrottledExecutor(fake)
	overloadedSpec := AttemptSpec{
		ChannelID:     "gemini",
		UpstreamModel: "model-overloaded",
		Credential:    NewCredentialSnapshot(1, 1, 1, []byte("key-1")),
	}
	normalSpec := AttemptSpec{
		ChannelID:     "gemini",
		UpstreamModel: "model-normal",
		Credential:    NewCredentialSnapshot(1, 1, 1, []byte("key-1")),
	}

	state := executor.registry.getState(overloadedSpec)
	state.nowFunc = func() time.Time { return currentTime }
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		currentTime = currentTime.Add(d)
		return nil
	}

	// First execute overloaded model - hits 503
	_ = executor.Execute(context.Background(), overloadedSpec)

	// Now execute normal model - must not pause
	var normalSlept bool
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		normalSlept = true
		return nil
	}

	normalResult := executor.Execute(context.Background(), normalSpec)
	if normalResult.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 for normal model, got %d", normalResult.StatusCode)
	}
	if normalSlept {
		t.Fatalf("normal model slept unexpectedly due to other model's pause")
	}
}

func TestGeminiModelHighDemandBoundedBackoff(t *testing.T) {
	registry := NewGeminiThrottleRegistry()
	baseTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	model := "gemini-3.8-flash"

	// 1st failure -> 20s
	d1 := registry.recordModelHighDemand(model, baseTime)
	if d1 != 20*time.Second {
		t.Fatalf("expected 20s backoff, got %v", d1)
	}

	// 2nd failure -> 40s
	d2 := registry.recordModelHighDemand(model, baseTime.Add(time.Second))
	if d2 != 40*time.Second {
		t.Fatalf("expected 40s backoff, got %v", d2)
	}

	// 3rd failure -> 60s (max backoff)
	d3 := registry.recordModelHighDemand(model, baseTime.Add(2*time.Second))
	if d3 != 60*time.Second {
		t.Fatalf("expected 60s backoff, got %v", d3)
	}

	// 4th failure -> 60s (max backoff)
	d4 := registry.recordModelHighDemand(model, baseTime.Add(3*time.Second))
	if d4 != 60*time.Second {
		t.Fatalf("expected max 60s backoff, got %v", d4)
	}

	// Reduce on success -> step 2 (60s) reduced by 2 steps to step 0 (20s)
	registry.reduceModelHighDemandOnSuccess(model)

	// Next failure after success -> step 1 (40s)
	d5 := registry.recordModelHighDemand(model, baseTime.Add(4*time.Second))
	if d5 != 40*time.Second {
		t.Fatalf("expected 40s backoff after 2-step reduction on success, got %v", d5)
	}
}

func TestGeminiDispatchNotSentDoesNotCountTowardsWindow(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	fake := &fakeExecutor{}
	fake.unaryFunc = func(ctx context.Context, spec AttemptSpec) AttemptResult {
		return AttemptResult{
			DispatchState: DispatchNotSent,
			Error: &ErrorEvidence{
				Kind:       ErrorKindHTTP,
				StatusCode: http.StatusTooManyRequests,
				Summary:    "local preparation skipped due to cooldown",
			},
		}
	}

	executor := NewGeminiThrottledExecutor(fake)
	spec := AttemptSpec{
		ChannelID:     "gemini",
		UpstreamModel: "gemini-3.8-flash",
		Credential:    NewCredentialSnapshot(1, 1, 1, []byte("key-1")),
	}

	state := executor.registry.getState(spec)
	state.nowFunc = func() time.Time { return currentTime }

	// Simulate 25 local undispatched attempts
	for i := 0; i < 25; i++ {
		res := executor.Execute(context.Background(), spec)
		if res.DispatchState != DispatchNotSent {
			t.Fatalf("expected DispatchNotSent, got %v", res.DispatchState)
		}
	}

	// Because none of the 25 attempts were dispatched upstream, requestCount must be 0 and throttled must be false.
	state.mu.Lock()
	count := state.requestCount
	throttled := state.throttled
	state.mu.Unlock()

	if count != 0 {
		t.Fatalf("expected requestCount 0 after undispatched attempts, got %d", count)
	}
	if throttled {
		t.Fatalf("expected throttled false after undispatched attempts, got true")
	}
}

func TestGeminiSyntheticRouteFailsOverFastWhenModelPaused(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	var callCount int

	fake := &fakeExecutor{}
	fake.unaryFunc = func(ctx context.Context, spec AttemptSpec) AttemptResult {
		callCount++
		return AttemptResult{
			DispatchState: DispatchMaybeSent,
			StatusCode:    http.StatusServiceUnavailable,
			Body:          []byte(`{"error":{"code":503,"message":"This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."}}`),
		}
	}

	executor := NewGeminiThrottledExecutor(fake)
	spec := AttemptSpec{
		ChannelID:     "gemini",
		UpstreamModel: "gemini-flash-latest",
		Synthetic:     true,
		Credential:    NewCredentialSnapshot(1, 1, 1, []byte("key-1")),
	}

	state := executor.registry.getState(spec)
	state.nowFunc = func() time.Time { return currentTime }

	// 1st synthetic attempt hits 503 -> records 1 min high demand pause
	res1 := executor.Execute(context.Background(), spec)
	if res1.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d", res1.StatusCode)
	}
	if callCount != 1 {
		t.Fatalf("callCount = %d, want 1", callCount)
	}

	// 2nd synthetic attempt 5 seconds later while model is paused:
	// must fail fast with DispatchNotSent and 503 WITHOUT invoking the fake executor again.
	currentTime = currentTime.Add(5 * time.Second)
	res2 := executor.Execute(context.Background(), spec)
	if res2.DispatchState != DispatchNotSent {
		t.Fatalf("expected DispatchNotSent on paused synthetic route, got %v", res2.DispatchState)
	}
	if res2.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 on paused synthetic route, got %d", res2.StatusCode)
	}
	if callCount != 1 {
		t.Fatalf("callCount = %d, want 1 (should fail fast without upstream HTTP call)", callCount)
	}
}

func TestGeminiWindowStartUpdatesAfterSleepAndIgnoresStaleRelease(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	state := newGeminiRateLimitState()
	state.nowFunc = func() time.Time { return currentTime }
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		currentTime = currentTime.Add(d)
		return nil
	}

	// Fill window 1, keeping request 1's release pending across the window boundary.
	slowRelease, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("req 1 failed: %v", err)
	}
	for i := 2; i <= GeminiProactiveLimit; i++ {
		rel, err := state.beforeSend(context.Background())
		if err != nil {
			t.Fatalf("req %d failed: %v", i, err)
		}
		rel(http.StatusOK, false)
	}

	// 21st request sleeps past 5m5s and starts window 2 at 12:05:05.
	rel21, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("req 21 failed: %v", err)
	}
	rel21(http.StatusOK, false)

	expectedWin2Start := time.Date(2026, 1, 1, 12, 5, 5, 0, time.UTC)
	state.mu.Lock()
	winStart := state.windowStart
	count := state.requestCount
	state.mu.Unlock()
	if !winStart.Equal(expectedWin2Start) {
		t.Fatalf("windowStart = %v, want %v", winStart, expectedWin2Start)
	}
	if count != 1 {
		t.Fatalf("requestCount = %d, want 1", count)
	}

	// Slow request from window 1 finishes now with status 0 or 429: must NOT alter window 2.
	slowRelease(0, false)
	state.mu.Lock()
	countAfterStale := state.requestCount
	throttledAfterStale := state.throttled
	state.mu.Unlock()
	if countAfterStale != 1 || throttledAfterStale {
		t.Fatalf("stale release mutated window 2: count=%d throttled=%v", countAfterStale, throttledAfterStale)
	}

	// 22nd request 10s later must stay in window 2 (count becomes 2, not reset).
	currentTime = currentTime.Add(10 * time.Second)
	rel22, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("req 22 failed: %v", err)
	}
	rel22(http.StatusOK, false)

	state.mu.Lock()
	count22 := state.requestCount
	state.mu.Unlock()
	if count22 != 2 {
		t.Fatalf("requestCount after req 22 = %d, want 2", count22)
	}
}

func TestGeminiWakingIntoThrottledWindowResleeps(t *testing.T) {
	currentTime := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	state := newGeminiRateLimitState()
	state.nowFunc = func() time.Time { return currentTime }

	sleepCount := 0
	state.sleepFunc = func(ctx context.Context, d time.Duration) error {
		sleepCount++
		if sleepCount == 1 {
			// Simulate waking up into a newer window that is already proactively throttled.
			state.mu.Lock()
			state.windowStart = currentTime.Add(2 * time.Minute)
			state.requestCount = GeminiProactiveLimit
			state.throttled = true
			state.mu.Unlock()
			currentTime = currentTime.Add(d)
			return nil
		}
		currentTime = currentTime.Add(d)
		return nil
	}

	// Fill window 1 so the next caller sleeps.
	for i := 1; i <= GeminiProactiveLimit; i++ {
		rel, err := state.beforeSend(context.Background())
		if err != nil {
			t.Fatalf("req %d failed: %v", i, err)
		}
		rel(http.StatusOK, false)
	}

	rel, err := state.beforeSend(context.Background())
	if err != nil {
		t.Fatalf("throttled req failed: %v", err)
	}
	rel(http.StatusOK, false)

	if sleepCount != 2 {
		t.Fatalf("expected caller waking into throttled window to re-sleep (sleepCount=2), got %d", sleepCount)
	}
}
