package execution

import (
	"context"
	"encoding/json"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestIsGeminiEmbeddingTarget(t *testing.T) {
	tests := []struct {
		name              string
		spec              AttemptSpec
		wantEmbedding     bool
		wantChatThrottled bool
	}{
		{
			name: "openai compatible gemini-embedding-001",
			spec: AttemptSpec{
				ChannelID:     "openai_compatible",
				Operation:     OperationEmbeddingsCreate,
				UpstreamModel: "gemini-embedding-001",
				Path:          "/embeddings",
				TargetConfig:  json.RawMessage(`{"base_url":"https://generativelanguage.googleapis.com/v1beta/openai/v1"}`),
			},
			wantEmbedding:     true,
			wantChatThrottled: false,
		},
		{
			name: "gemini native embeddings",
			spec: AttemptSpec{
				ChannelID:     "gemini",
				Operation:     OperationEmbeddingsCreate,
				UpstreamModel: "text-embedding-004",
				Path:          "/v1beta/models/text-embedding-004:embedContent",
			},
			wantEmbedding:     true,
			wantChatThrottled: false,
		},
		{
			name: "openai compatible google host even without gemini model name",
			spec: AttemptSpec{
				ChannelID:     "openai_compatible",
				Operation:     OperationEmbeddingsCreate,
				UpstreamModel: "text-embedding-004",
				TargetConfig:  json.RawMessage(`{"base_url":"https://generativelanguage.googleapis.com/v1beta/openai/v1"}`),
			},
			wantEmbedding:     true,
			wantChatThrottled: false,
		},
		{
			name: "openai non-gemini embeddings excluded",
			spec: AttemptSpec{
				ChannelID:     "openai",
				Operation:     OperationEmbeddingsCreate,
				UpstreamModel: "text-embedding-3-small",
				Path:          "/v1/embeddings",
			},
			wantEmbedding:     false,
			wantChatThrottled: false,
		},
		{
			name: "gemini chat completion uses chat throttle not embedding throttle",
			spec: AttemptSpec{
				ChannelID:     "gemini",
				Operation:     OperationChatCompletion,
				UpstreamModel: "gemini-2.5-pro",
				Path:          "/v1beta/models/gemini-2.5-pro:generateContent",
			},
			wantEmbedding:     false,
			wantChatThrottled: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := isGeminiEmbeddingTarget(tc.spec); got != tc.wantEmbedding {
				t.Fatalf("isGeminiEmbeddingTarget = %v, want %v", got, tc.wantEmbedding)
			}
			if got := isGeminiThrottledTarget(tc.spec); got != tc.wantChatThrottled {
				t.Fatalf("isGeminiThrottledTarget = %v, want %v", got, tc.wantChatThrottled)
			}
		})
	}
}

func TestGeminiEmbeddingThrottlerPerKeyAndGlobalPacing(t *testing.T) {
	currentTime := time.Date(2026, 12, 7, 0, 0, 0, 0, time.UTC)
	var mu sync.Mutex
	var sleeps []time.Duration

	throttler := newGeminiEmbeddingThrottler()
	throttler.nowFunc = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return currentTime
	}
	throttler.sleepFunc = func(ctx context.Context, d time.Duration) error {
		mu.Lock()
		sleeps = append(sleeps, d)
		currentTime = currentTime.Add(d)
		mu.Unlock()
		return nil
	}

	// First request on credential 65 dispatches immediately.
	done1, err := throttler.acquire(context.Background(), 65)
	if err != nil {
		t.Fatalf("acquire cred 65 #1: %v", err)
	}
	done1(http.StatusOK)

	// Second request on credential 66 (different key) only waits for globalMinInterval (125ms), not 4s.
	done2, err := throttler.acquire(context.Background(), 66)
	if err != nil {
		t.Fatalf("acquire cred 66: %v", err)
	}
	done2(http.StatusOK)

	if len(sleeps) != 1 || sleeps[0] != GeminiEmbeddingGlobalMinInterval {
		t.Fatalf("sleeps after cred 66 = %v, want [%v]", sleeps, GeminiEmbeddingGlobalMinInterval)
	}

	// Second request on credential 65 must wait perKeyMinInterval minus elapsed 125ms.
	done3, err := throttler.acquire(context.Background(), 65)
	if err != nil {
		t.Fatalf("acquire cred 65 #2: %v", err)
	}
	done3(http.StatusOK)

	wantKeyWait := GeminiEmbeddingPerKeyMinInterval - GeminiEmbeddingGlobalMinInterval
	if len(sleeps) != 2 || sleeps[1] != wantKeyWait {
		t.Fatalf("sleeps after cred 65 #2 = %v, want second sleep %v", sleeps, wantKeyWait)
	}

	// Key 67 arriving right after cred 65 reservation must NOT be blocked by cred 65's 4s key reservation.
	done4, err := throttler.acquire(context.Background(), 67)
	if err != nil {
		t.Fatalf("acquire cred 67: %v", err)
	}
	done4(http.StatusOK)
	if len(sleeps) != 2 {
		t.Fatalf("cred 67 slept unexpectedly: %v", sleeps)
	}
}

func TestGeminiEmbeddingThrottlerConcurrencyCapAnd429Backoff(t *testing.T) {
	fake := &fakeExecutor{}
	var inFlight atomic.Int32
	var maxSeen atomic.Int32
	gate := make(chan struct{})

	fake.unaryFunc = func(ctx context.Context, spec AttemptSpec) AttemptResult {
		cur := inFlight.Add(1)
		for {
			prev := maxSeen.Load()
			if cur <= prev || maxSeen.CompareAndSwap(prev, cur) {
				break
			}
		}
		<-gate
		inFlight.Add(-1)
		return AttemptResult{
			DispatchState: DispatchMaybeSent,
			StatusCode:    http.StatusOK,
		}
	}

	executor := NewGeminiThrottledExecutor(fake)
	baseSpec := AttemptSpec{
		ChannelID:     "openai_compatible",
		Operation:     OperationEmbeddingsCreate,
		UpstreamModel: "gemini-embedding-001",
		Path:          "/embeddings",
	}
	throttler := executor.registry.getEmbeddingThrottler(baseSpec)
	throttler.globalInterval = 0
	throttler.baseGlobalGap = 0
	throttler.perKeyGap = 0

	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			spec := baseSpec
			spec.Credential = NewCredentialSnapshot(uint(65+idx), 1, 1, []byte("k"))
			res := executor.Execute(context.Background(), spec)
			if res.StatusCode != http.StatusOK {
				t.Errorf("request %d status = %d, want 200", idx, res.StatusCode)
			}
		}(i)
	}

	// Allow goroutines to saturate the 8-slot semaphore before releasing the gate.
	time.Sleep(40 * time.Millisecond)
	close(gate)
	wg.Wait()

	if maxSeen.Load() > GeminiEmbeddingMaxConcurrent {
		t.Fatalf("max concurrent = %d, exceeded cap %d", maxSeen.Load(), GeminiEmbeddingMaxConcurrent)
	}

	// Verify 429 increases globalInterval smoothly and 200 decays it back.
	throttler2 := newGeminiEmbeddingThrottler()
	throttler2.recordOutcome(65, http.StatusTooManyRequests)
	if throttler2.globalInterval != 2*GeminiEmbeddingGlobalMinInterval {
		t.Fatalf("after 1st 429 globalInterval = %v, want %v", throttler2.globalInterval, 2*GeminiEmbeddingGlobalMinInterval)
	}
	throttler2.recordOutcome(66, http.StatusTooManyRequests)
	if throttler2.globalInterval != 4*GeminiEmbeddingGlobalMinInterval {
		t.Fatalf("after 2nd 429 globalInterval = %v, want %v", throttler2.globalInterval, 4*GeminiEmbeddingGlobalMinInterval)
	}
	throttler2.recordOutcome(67, http.StatusOK)
	if throttler2.globalInterval != 2*GeminiEmbeddingGlobalMinInterval {
		t.Fatalf("after 200 decay globalInterval = %v, want %v", throttler2.globalInterval, 2*GeminiEmbeddingGlobalMinInterval)
	}
}

func TestGeminiEmbeddingThrottlerDoesNotHitChatProactiveWindow(t *testing.T) {
	var callCount atomic.Int32
	fake := &fakeExecutor{}
	fake.unaryFunc = func(ctx context.Context, spec AttemptSpec) AttemptResult {
		callCount.Add(1)
		return AttemptResult{DispatchState: DispatchMaybeSent, StatusCode: http.StatusOK}
	}

	executor := NewGeminiThrottledExecutor(fake)
	spec := AttemptSpec{
		ChannelID:     "openai_compatible",
		Operation:     OperationEmbeddingsCreate,
		UpstreamModel: "gemini-embedding-001",
		Path:          "/embeddings",
	}
	throttler := executor.registry.getEmbeddingThrottler(spec)
	throttler.globalInterval = 0
	throttler.baseGlobalGap = 0
	throttler.perKeyGap = 0

	// 25 embedding requests exceed GeminiProactiveLimit (20) but must all pass without 5-minute block.
	for i := 0; i < 25; i++ {
		s := spec
		s.Credential = NewCredentialSnapshot(uint(65+i), 1, 1, []byte("k"))
		res := executor.Execute(context.Background(), s)
		if res.StatusCode != http.StatusOK {
			t.Fatalf("embedding %d failed: %v", i, res.Error)
		}
	}
	if callCount.Load() != 25 {
		t.Fatalf("callCount = %d, want 25", callCount.Load())
	}
}
