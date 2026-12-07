package redact

import "testing"

func TestExtractErrorMessageSupportsJSONArray(t *testing.T) {
	body := []byte(`[{"error":{"code":429,"message":"Resource has been exhausted (e.g. check quota).","status":"RESOURCE_EXHAUSTED"}}]`)
	got := ExtractErrorMessage(body)
	want := "Resource has been exhausted (e.g. check quota)."
	if got != want {
		t.Fatalf("ExtractErrorMessage() = %q, want %q", got, want)
	}
}
