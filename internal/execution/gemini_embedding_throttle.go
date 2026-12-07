package execution

import (
	"context"
	"encoding/json"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"
)

const (
	GeminiEmbeddingMaxConcurrent     = 8
	GeminiEmbeddingGlobalMinInterval = 125 * time.Millisecond
	GeminiEmbeddingMaxGlobalInterval = 4 * time.Second
	GeminiEmbeddingPerKeyMinInterval = 4 * time.Second
)

func isGeminiEmbeddingTarget(spec AttemptSpec) bool {
	if spec.Operation != OperationEmbeddingsCreate {
		return false
	}
	channelID := strings.ToLower(strings.TrimSpace(spec.ChannelID))
	if channelID == "gemini" || channelID == "vertex" || channelID == "google" || channelID == "google-vertex" {
		return true
	}
	if strings.Contains(strings.ToLower(geminiTargetModel(spec)), "gemini") {
		return true
	}
	return targetConfigContainsHost(spec.TargetConfig, "generativelanguage.googleapis.com")
}

func targetConfigContainsHost(raw json.RawMessage, host string) bool {
	if len(raw) == 0 {
		return false
	}
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return false
	}
	host = strings.ToLower(host)
	for _, key := range []string{"base_url", "baseURL", "endpoint", "url"} {
		if val, ok := payload[key].(string); ok {
			if strings.Contains(strings.ToLower(val), host) {
				return true
			}
		}
	}
	return false
}

type GeminiEmbeddingThrottler struct {
	sem chan struct{}

	mu               sync.Mutex
	nextGlobalAt     time.Time
	globalInterval   time.Duration
	baseGlobalGap    time.Duration
	maxGlobalGap     time.Duration
	perKeyGap        time.Duration
	nextPerKeyAt     map[uint]time.Time
	consecutive429s  int

	nowFunc   func() time.Time
	sleepFunc func(ctx context.Context, d time.Duration) error
}

func newGeminiEmbeddingThrottler() *GeminiEmbeddingThrottler {
	return &GeminiEmbeddingThrottler{
		sem:            make(chan struct{}, GeminiEmbeddingMaxConcurrent),
		globalInterval: GeminiEmbeddingGlobalMinInterval,
		baseGlobalGap:  GeminiEmbeddingGlobalMinInterval,
		maxGlobalGap:   GeminiEmbeddingMaxGlobalInterval,
		perKeyGap:      GeminiEmbeddingPerKeyMinInterval,
		nextPerKeyAt:   make(map[uint]time.Time),
	}
}

func (t *GeminiEmbeddingThrottler) now() time.Time {
	if t.nowFunc != nil {
		return t.nowFunc()
	}
	return time.Now()
}

func (t *GeminiEmbeddingThrottler) sleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return nil
	}
	if t.sleepFunc != nil {
		return t.sleepFunc(ctx, d)
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func (t *GeminiEmbeddingThrottler) acquire(ctx context.Context, credentialID uint) (func(statusCode int), error) {
	t.mu.Lock()
	now := t.now()
	globalTarget := now
	if t.nextGlobalAt.After(globalTarget) {
		globalTarget = t.nextGlobalAt
	}
	t.nextGlobalAt = globalTarget.Add(t.globalInterval)

	target := globalTarget
	if credentialID != 0 {
		if keyNext, ok := t.nextPerKeyAt[credentialID]; ok && keyNext.After(target) {
			target = keyNext
		}
		t.nextPerKeyAt[credentialID] = target.Add(t.perKeyGap)
	}
	wait := target.Sub(now)
	t.mu.Unlock()

	if wait > 0 {
		if wait >= time.Second {
			log.Printf("[gemini-embedding-throttle] pacing credential=%d for %v", credentialID, wait)
		}
		if err := t.sleep(ctx, wait); err != nil {
			return nil, err
		}
	}

	select {
	case t.sem <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	var released sync.Once
	return func(statusCode int) {
		released.Do(func() {
			<-t.sem
			t.recordOutcome(credentialID, statusCode)
		})
	}, nil
}

func (t *GeminiEmbeddingThrottler) recordOutcome(credentialID uint, statusCode int) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if statusCode == http.StatusTooManyRequests {
		t.consecutive429s++
		nextGap := t.globalInterval * 2
		if nextGap < t.baseGlobalGap*2 {
			nextGap = t.baseGlobalGap * 2
		}
		if nextGap > t.maxGlobalGap {
			nextGap = t.maxGlobalGap
		}
		t.globalInterval = nextGap
		now := t.now()
		if backoffUntil := now.Add(nextGap); backoffUntil.After(t.nextGlobalAt) {
			t.nextGlobalAt = backoffUntil
		}
		if credentialID != 0 {
			if keyUntil := now.Add(t.perKeyGap); keyUntil.After(t.nextPerKeyAt[credentialID]) {
				t.nextPerKeyAt[credentialID] = keyUntil
			}
		}
		return
	}

	if statusCode >= http.StatusOK && statusCode < http.StatusMultipleChoices {
		t.consecutive429s = 0
		if t.globalInterval > t.baseGlobalGap {
			t.globalInterval = t.globalInterval / 2
			if t.globalInterval < t.baseGlobalGap {
				t.globalInterval = t.baseGlobalGap
			}
		}
	}
}

func (t *GeminiEmbeddingThrottler) execute(ctx context.Context, inner Executor, spec AttemptSpec) AttemptResult {
	done, err := t.acquire(ctx, spec.Credential.ID)
	if err != nil {
		return AttemptResult{
			DispatchState: DispatchNotSent,
			Error: &ErrorEvidence{
				Kind:         ErrorKindCanceled,
				OriginHint:   ErrorOriginClient,
				ScopeHint:    ErrorScopeRequest,
				Summary:      "request canceled while waiting in embedding throttle queue: " + err.Error(),
				ReplaySafety: ReplaySafetyRejectedBeforeProcessing,
			},
		}
	}

	result := inner.Execute(ctx, spec)
	if result.DispatchState == DispatchNotSent {
		done(0)
		return result
	}

	statusCode := result.StatusCode
	if statusCode == 0 && result.Error != nil && result.Error.StatusCode != 0 {
		statusCode = result.Error.StatusCode
	}
	done(statusCode)
	return result
}

func (r *GeminiThrottleRegistry) getEmbeddingThrottler(spec AttemptSpec) *GeminiEmbeddingThrottler {
	key := channelKey(spec)
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.embeddingThrottlers == nil {
		r.embeddingThrottlers = make(map[string]*GeminiEmbeddingThrottler)
	}
	throttler, exists := r.embeddingThrottlers[key]
	if !exists {
		throttler = newGeminiEmbeddingThrottler()
		r.embeddingThrottlers[key] = throttler
	}
	return throttler
}
