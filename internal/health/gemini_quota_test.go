package health

import (
	"net/http"
	"testing"
	"time"

	"gpt-load/internal/execution"
)

func TestGeminiFreeTierQuotaDecision(t *testing.T) {
	now := time.Date(2026, 9, 9, 12, 0, 0, 0, time.UTC)

	tests := []struct {
		name         string
		attempt      ExecutionAttempt
		wantMatch    bool
		wantScope    execution.ErrorScope
		wantEffect   Effect
		wantRetry    RetryDirective
		wantRuleID   RuleID
		wantCooldown time.Time
	}{
		{
			name: "exact gemini free tier quota error message",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
				Evidence: &execution.ErrorEvidence{
					Kind:       execution.ErrorKindHTTP,
					StatusCode: http.StatusTooManyRequests,
					Summary:    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 15",
				},
			},
			wantMatch:  true,
			wantScope:  execution.ErrorScopeModel,
			wantEffect: EffectCooldownModel,
			wantRetry:  RetryNextCandidate,
			wantRuleID: RuleID("gemini.free_tier_quota_model_cooldown"),
		},
		{
			name: "gemini free tier quota error message with please retry in duration",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
				Evidence: &execution.ErrorEvidence{
					Kind:       execution.ErrorKindHTTP,
					StatusCode: http.StatusTooManyRequests,
					Summary:    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-3.6-flash Please retry in 3h7m1.473191079s.",
				},
			},
			wantMatch:    true,
			wantScope:    execution.ErrorScopeModel,
			wantEffect:   EffectCooldownModel,
			wantRetry:    RetryNextCandidate,
			wantRuleID:   RuleID("gemini.free_tier_quota_model_cooldown"),
			wantCooldown: now.Add(3*time.Hour + 7*time.Minute + 1473191079*time.Nanosecond),
		},
		{
			name: "case insensitive metric match in code or summary",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
				Evidence: &execution.ErrorEvidence{
					Kind:       execution.ErrorKindHTTP,
					StatusCode: http.StatusTooManyRequests,
					Summary:    "Resource has been exhausted: generativelanguage.googleapis.com/generate_content_free_tier_requests",
				},
			},
			wantMatch:  true,
			wantScope:  execution.ErrorScopeModel,
			wantEffect: EffectCooldownModel,
			wantRetry:  RetryNextCandidate,
			wantRuleID: RuleID("gemini.free_tier_quota_model_cooldown"),
		},
		{
			name: "other rate limit error does not trigger gemini free tier cooldown",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
				Evidence: &execution.ErrorEvidence{
					Kind:       execution.ErrorKindHTTP,
					StatusCode: http.StatusTooManyRequests,
					Summary:    "rate limit exceeded",
				},
			},
			wantMatch: false,
		},
		{
			name: "gemini input token count quota error returns client error and retry none",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
				Evidence: &execution.ErrorEvidence{
					Kind:       execution.ErrorKindHTTP,
					StatusCode: http.StatusTooManyRequests,
					Summary:    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 250000, model: gemini-3.8-flash",
				},
			},
			wantMatch:  true,
			wantScope:  execution.ErrorScopeRequest,
			wantEffect: EffectNone,
			wantRetry:  RetryNone,
			wantRuleID: RuleID("gemini.input_token_limit_exceeded"),
		},
		{
			name: "gemini real world input token count error with description per minute returns client error and retry none",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
				Evidence: &execution.ErrorEvidence{
					Kind:       execution.ErrorKindHTTP,
					StatusCode: http.StatusTooManyRequests,
					Summary:    "You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 250000, model: gemini-3.8-flash, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://ai.google.dev/gemini-api/docs/rate-limits. Please retry in 26.821549292s.",
				},
			},
			wantMatch:  true,
			wantScope:  execution.ErrorScopeRequest,
			wantEffect: EffectNone,
			wantRetry:  RetryNone,
			wantRuleID: RuleID("gemini.input_token_limit_exceeded"),
		},
		{
			name: "gemini input token per minute error is retryable and does not trigger immediate client error termination",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
				Evidence: &execution.ErrorEvidence{
					Kind:       execution.ErrorKindHTTP,
					StatusCode: http.StatusTooManyRequests,
					Summary:    "Rate limit exceeded for input token count per minute",
				},
			},
			wantMatch: false,
		},
		{
			name: "nil evidence does not match",
			attempt: ExecutionAttempt{
				StatusCode: http.StatusTooManyRequests,
				Now:        now,
			},
			wantMatch: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			decision, matched := geminiFreeTierQuotaDecision(tc.attempt)
			if matched != tc.wantMatch {
				t.Fatalf("matched = %v, want %v", matched, tc.wantMatch)
			}
			if !matched {
				return
			}
			expectedCategory := FailureCategoryRateLimited
			if tc.wantRuleID == "gemini.input_token_limit_exceeded" {
				expectedCategory = FailureCategoryClientError
			}
			if decision.Category != expectedCategory {
				t.Errorf("Category = %v, want %v", decision.Category, expectedCategory)
			}
			if decision.Scope != tc.wantScope {
				t.Errorf("Scope = %v, want %v", decision.Scope, tc.wantScope)
			}
			if decision.Effect != tc.wantEffect {
				t.Errorf("Effect = %v, want %v", decision.Effect, tc.wantEffect)
			}
			if decision.Retry != tc.wantRetry {
				t.Errorf("Retry = %v, want %v", decision.Retry, tc.wantRetry)
			}
			if decision.RuleID != tc.wantRuleID {
				t.Errorf("RuleID = %v, want %v", decision.RuleID, tc.wantRuleID)
			}

			if tc.wantRuleID == "gemini.input_token_limit_exceeded" {
				if !decision.CooldownUntil.IsZero() {
					t.Errorf("CooldownUntil = %v, want zero time", decision.CooldownUntil)
				}
				return
			}

			if !tc.wantCooldown.IsZero() {
				if !decision.CooldownUntil.Equal(tc.wantCooldown) {
					t.Errorf("CooldownUntil = %v, want %v", decision.CooldownUntil, tc.wantCooldown)
				}
			} else {
				nowUTC := tc.attempt.Now.UTC()
				expectedCooldown := time.Date(nowUTC.Year(), nowUTC.Month(), nowUTC.Day()+1, 0, 0, 0, 0, time.UTC)
				if !decision.CooldownUntil.Equal(expectedCooldown) {
					t.Errorf("CooldownUntil = %v, want %v", decision.CooldownUntil, expectedCooldown)
				}
			}
		})
	}
}

func TestJudgeExecutionGeminiFreeTierQuota(t *testing.T) {
	now := time.Date(2026, 9, 9, 12, 0, 0, 0, time.UTC)
	attempt := ExecutionAttempt{
		DispatchState: execution.DispatchMaybeSent,
		StatusCode:    http.StatusTooManyRequests,
		Now:           now,
		Evidence: &execution.ErrorEvidence{
			Kind:       execution.ErrorKindHTTP,
			StatusCode: http.StatusTooManyRequests,
			Summary:    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 15 per minute",
		},
	}

	context := DecisionContext{
		Operation:                execution.OperationChatCompletion,
		DefaultRateLimitCooldown: time.Minute,
	}

	decision := JudgeExecution(attempt, context)

	if decision.Category != FailureCategoryRateLimited {
		t.Errorf("Category = %v, want %v", decision.Category, FailureCategoryRateLimited)
	}
	if decision.Effect != EffectCooldownModel {
		t.Errorf("Effect = %v, want %v (built-in model cooldown)", decision.Effect, EffectCooldownModel)
	}
	if decision.Scope != execution.ErrorScopeModel {
		t.Errorf("Scope = %v, want %v", decision.Scope, execution.ErrorScopeModel)
	}
	if decision.Retry != RetryNextCandidate {
		t.Errorf("Retry = %v, want %v", decision.Retry, RetryNextCandidate)
	}

	nowUTC := now.UTC()
	expectedCooldown := time.Date(nowUTC.Year(), nowUTC.Month(), nowUTC.Day()+1, 0, 0, 0, 0, time.UTC)
	if !decision.CooldownUntil.Equal(expectedCooldown) {
		t.Errorf("CooldownUntil = %v, want %v (midnight UTC)", decision.CooldownUntil, expectedCooldown)
	}
}

func TestGeminiHighDemandDecision(t *testing.T) {
	now := time.Date(2026, 9, 9, 12, 0, 0, 0, time.UTC)
	summary := "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."
	attempt := ExecutionAttempt{
		StatusCode: http.StatusServiceUnavailable,
		Now:        now,
		Evidence: &execution.ErrorEvidence{
			Kind:       execution.ErrorKindHTTP,
			StatusCode: http.StatusServiceUnavailable,
			Summary:    summary,
		},
	}

	context := DecisionContext{
		CredentialID: 42,
		GroupID:      1,
		Model:        "gemini-1.5-flash",
	}

	// 1st hit -> 20s delay (step 0)
	d1, matched := geminiHighDemandDecision(attempt, context)
	if !matched {
		t.Fatalf("first attempt should match")
	}
	if d1.Effect != EffectCooldownModel || d1.Scope != execution.ErrorScopeModel {
		t.Errorf("Effect/Scope mismatch: effect=%v, scope=%v", d1.Effect, d1.Scope)
	}
	if d1.RuleID != "gemini.high_demand_model_cooldown" {
		t.Errorf("RuleID mismatch: %v", d1.RuleID)
	}
	expected1 := now.Add(20 * time.Second)
	if !d1.CooldownUntil.Equal(expected1) {
		t.Errorf("CooldownUntil = %v, want %v", d1.CooldownUntil, expected1)
	}

	// 2nd hit (soon after) -> 40s delay (step 1)
	attempt2 := attempt
	attempt2.Now = now.Add(time.Second)
	d2, _ := geminiHighDemandDecision(attempt2, context)
	expected2 := attempt2.Now.Add(40 * time.Second)
	if !d2.CooldownUntil.Equal(expected2) {
		t.Errorf("CooldownUntil = %v, want %v", d2.CooldownUntil, expected2)
	}

	// 3rd hit (soon after) -> 60s delay (step 2, max backoff)
	attempt3 := attempt
	attempt3.Now = attempt2.Now.Add(time.Second)
	d3, _ := geminiHighDemandDecision(attempt3, context)
	expected3 := attempt3.Now.Add(60 * time.Second)
	if !d3.CooldownUntil.Equal(expected3) {
		t.Errorf("CooldownUntil = %v, want %v", d3.CooldownUntil, expected3)
	}

	// 4th hit (soon after) -> 60s delay (step 2, max backoff)
	attempt3b := attempt
	attempt3b.Now = attempt3.Now.Add(time.Second)
	d3b, _ := geminiHighDemandDecision(attempt3b, context)
	expected3b := attempt3b.Now.Add(60 * time.Second)
	if !d3b.CooldownUntil.Equal(expected3b) {
		t.Errorf("CooldownUntil = %v, want %v (max backoff 60s)", d3b.CooldownUntil, expected3b)
	}

	// Successful request triggers ReduceGeminiBackoffOnSuccess (reduces step 2 -> step 0: 20s)
	ReduceGeminiBackoffOnSuccess(context.GroupID, context.Model)

	// Next hit should be step 1 (40s) after stepping up from step 0
	attempt4 := attempt
	attempt4.Now = attempt3b.Now.Add(time.Second)
	d4, _ := geminiHighDemandDecision(attempt4, context)
	expected4 := attempt4.Now.Add(40 * time.Second)
	if !d4.CooldownUntil.Equal(expected4) {
		t.Errorf("CooldownUntil = %v, want %v (reduced 2 steps on success then stepped up)", d4.CooldownUntil, expected4)
	}
}

func TestJudgeExecutionGeminiHighDemand(t *testing.T) {
	now := time.Date(2026, 9, 9, 12, 0, 0, 0, time.UTC)
	attempt := ExecutionAttempt{
		DispatchState: execution.DispatchMaybeSent,
		StatusCode:    http.StatusServiceUnavailable,
		Now:           now,
		Evidence: &execution.ErrorEvidence{
			Kind:       execution.ErrorKindHTTP,
			StatusCode: http.StatusServiceUnavailable,
			Summary:    "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",
		},
	}

	context := DecisionContext{
		Operation:                execution.OperationChatCompletion,
		DefaultRateLimitCooldown: time.Minute,
		CredentialID:             99,
		GroupID:                  1,
		Model:                    "gemini-2.5-pro",
	}

	decision := JudgeExecution(attempt, context)

	if decision.Category != FailureCategoryRateLimited {
		t.Errorf("Category = %v, want %v", decision.Category, FailureCategoryRateLimited)
	}
	if decision.Effect != EffectCooldownModel {
		t.Errorf("Effect = %v, want %v", decision.Effect, EffectCooldownModel)
	}
	if decision.Scope != execution.ErrorScopeModel {
		t.Errorf("Scope = %v, want %v", decision.Scope, execution.ErrorScopeModel)
	}
	if decision.Retry != RetryNextCandidate {
		t.Errorf("Retry = %v, want %v", decision.Retry, RetryNextCandidate)
	}
	if decision.RuleID != "gemini.high_demand_model_cooldown" {
		t.Errorf("RuleID = %v, want gemini.high_demand_model_cooldown", decision.RuleID)
	}
	expected := now.Add(20 * time.Second)
	if !decision.CooldownUntil.Equal(expected) {
		t.Errorf("CooldownUntil = %v, want %v", decision.CooldownUntil, expected)
	}
}

func TestParseGeminiQuotaModel(t *testing.T) {
	tests := []struct {
		name      string
		text      string
		wantModel string
		wantOk    bool
	}{
		{
			name: "exact user error message with description",
			text: "You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-4-hydrogen, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits. Please retry in 5h39m19.721767853s.",
			wantModel: "gemini-4-hydrogen",
			wantOk:    true,
		},
		{
			name: "error message with please retry in duration without comma",
			text: "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-3.6-flash Please retry in 3h7m1.473191079s.",
			wantModel: "gemini-3.6-flash",
			wantOk:    true,
		},
		{
			name: "error message without model",
			text: "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 15",
			wantModel: "",
			wantOk:    false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotModel, gotOk := ParseGeminiQuotaModel(tt.text)
			if gotOk != tt.wantOk {
				t.Fatalf("ParseGeminiQuotaModel() ok = %v, want %v", gotOk, tt.wantOk)
			}
			if gotModel != tt.wantModel {
				t.Fatalf("ParseGeminiQuotaModel() model = %q, want %q", gotModel, tt.wantModel)
			}
		})
	}
}

func TestEmbeddingRateLimitJitterSpreadsCooldown(t *testing.T) {
	now := time.Date(2026, 12, 7, 0, 0, 0, 0, time.UTC)
	seen := make(map[time.Duration]bool)

	for credID := uint(65); credID <= 96; credID++ {
		decision := JudgeExecution(ExecutionAttempt{
			DispatchState: execution.DispatchMaybeSent,
			StatusCode:    http.StatusTooManyRequests,
			Evidence: &execution.ErrorEvidence{
				Kind:         execution.ErrorKindHTTP,
				Hint:         execution.FailureHintRateLimited,
				StatusCode:   http.StatusTooManyRequests,
				Summary:      "Upstream rate limited the request.",
				ReplaySafety: execution.ReplaySafetyRejectedBeforeProcessing,
			},
			Now: now,
		}, DecisionContext{
			Method:                   http.MethodPost,
			Operation:                execution.OperationEmbeddingsCreate,
			DefaultRateLimitCooldown: time.Minute,
			CredentialID:             credID,
		})

		if decision.RuleID != "rate_limit.model.default_cooldown" {
			t.Fatalf("cred %d RuleID = %q, want rate_limit.model.default_cooldown", credID, decision.RuleID)
		}
		cooldown := decision.CooldownUntil.Sub(now)
		if cooldown < 45*time.Second || cooldown > 75*time.Second {
			t.Fatalf("cred %d cooldown = %v, want in [45s, 75s]", credID, cooldown)
		}
		seen[cooldown] = true
	}

	if len(seen) < 10 {
		t.Fatalf("expected jittered cooldowns across 32 keys, got only %d distinct durations", len(seen))
	}
}
