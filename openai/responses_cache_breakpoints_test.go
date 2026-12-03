package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A system prompt with a shared part, a hint, then per-conversation text, as
// Builder's front desk sends it: the shared part is the cacheable prefix.
var breakpointSystemPrompt = content.Content{
	&content.Text{Text: "shared instructions"},
	&content.CacheHint{Duration: "long"},
	&content.Text{Text: "this project's details"},
}

var breakpointMessages = []llms.Message{{Role: "user", Content: content.Content{
	&content.Text{Text: "hi"},
	&content.CacheHint{Duration: "short"},
}}}

// generateCapturingBody runs one Responses request against a local server and
// returns the JSON body it received.
func generateCapturingBody(t *testing.T, api *ResponsesAPI) map[string]any {
	t.Helper()
	var body map[string]any
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"response.completed\"}\n\n"))
	}))
	defer ts.Close()

	stream := api.WithEndpoint(ts.URL, "Test").Generate(context.Background(), breakpointSystemPrompt, breakpointMessages, nil, nil)
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())
	return body
}

const expectedBreakpointInput = `[
	{"type":"message","role":"system","content":[
		{"type":"input_text","text":"shared instructions","prompt_cache_breakpoint":{"mode":"explicit","ttl":"12h"}},
		{"type":"input_text","text":"this project's details"}
	]},
	{"type":"message","role":"user","content":[
		{"type":"input_text","text":"hi","prompt_cache_breakpoint":{"mode":"explicit"}}
	]}
]`

func TestResponsesAPI_PromptCacheBreakpointsMarkEachHint(t *testing.T) {
	body := generateCapturingBody(t, NewResponsesAPI("", "gpt-6").WithPromptCacheBreakpoints())

	input, err := json.Marshal(body["input"])
	require.NoError(t, err)
	assert.JSONEq(t, expectedBreakpointInput, string(input))
	assert.NotContains(t, body, "instructions")
	// The long hint's lifetime is on its breakpoint; the older-model
	// retention setting would be a second, conflicting lifetime.
	assert.NotContains(t, body, "prompt_cache_retention")
}

// Without the option the hints are dropped as before, because models older
// than GPT-5.6 refuse any breakpoint.
func TestResponsesAPI_WithoutPromptCacheBreakpointsSendsNone(t *testing.T) {
	body := generateCapturingBody(t, NewResponsesAPI("", "gpt-5.5"))

	input, err := json.Marshal(body["input"])
	require.NoError(t, err)
	assert.NotContains(t, string(input), "prompt_cache_breakpoint")
	assert.Equal(t, "24h", body["prompt_cache_retention"])
}

func TestWebSocketResponsesAPI_PromptCacheBreakpointsMarkEachHint(t *testing.T) {
	requests := make(chan map[string]any, 1)
	server := newChainRefusingWSServer(t, requests, "")
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-6").WithEndpoint(wsEndpoint(server), "Test").WithPromptCacheBreakpoints()
	defer provider.Close()

	stream := provider.Generate(context.Background(), breakpointSystemPrompt, breakpointMessages, nil, nil)
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	req := <-requests
	input, err := json.Marshal(req["input"])
	require.NoError(t, err)
	assert.JSONEq(t, expectedBreakpointInput, string(input))
}

// A breakpoint goes on the block before the hint when that block can carry
// one (text or image, both verified live 2026-12-03); a hint after a file or
// at the start marks nothing.
func TestConvertContentToInputContent_BreakpointOnlyOnTextAndImage(t *testing.T) {
	inputs, err := convertContentToInputContent(content.Content{
		&content.CacheHint{Duration: "short"},
		&content.ImageURL{URL: "https://example.com/a.png"},
		&content.CacheHint{Duration: "short"},
		&content.DocumentURL{URL: "https://example.com/report.pdf"},
		&content.CacheHint{Duration: "long"},
	}, true)
	require.NoError(t, err)
	encoded, err := json.Marshal(inputs)
	require.NoError(t, err)
	assert.JSONEq(t, `[
		{"type":"input_image","image_url":"https://example.com/a.png","detail":"auto","prompt_cache_breakpoint":{"mode":"explicit"}},
		{"type":"input_file","filename":"document.pdf","file_url":"https://example.com/report.pdf"}
	]`, string(encoded))
}
