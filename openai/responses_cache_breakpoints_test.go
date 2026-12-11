package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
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

// generateCapturingRequest runs one Responses request against a local server
// and returns the body it received, as sent.
func generateCapturingRequest(t *testing.T, api *ResponsesAPI, systemPrompt content.Content, messages []llms.Message) []byte {
	t.Helper()
	var body []byte
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var err error
		body, err = io.ReadAll(r.Body)
		require.NoError(t, err)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"response.completed\"}\n\n"))
	}))
	defer ts.Close()

	stream := api.WithEndpoint(ts.URL, "Test").Generate(context.Background(), systemPrompt, messages, nil, nil)
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())
	return body
}

// generateCapturingBody is generateCapturingRequest with the body decoded.
func generateCapturingBody(t *testing.T, api *ResponsesAPI, systemPrompt content.Content, messages []llms.Message) map[string]any {
	t.Helper()
	var body map[string]any
	require.NoError(t, json.Unmarshal(generateCapturingRequest(t, api, systemPrompt, messages), &body))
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
	body := generateCapturingBody(t, NewResponsesAPI("", "gpt-6").WithPromptCacheBreakpoints(), breakpointSystemPrompt, breakpointMessages)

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
	body := generateCapturingBody(t, NewResponsesAPI("", "gpt-5.5"), breakpointSystemPrompt, breakpointMessages)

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

// A breakpoint goes on the text, image or file block before the hint (all
// three verified live 2026-12-03); a hint with no block before it marks
// nothing.
func TestInputContent_BreakpointOnTheBlockBeforeEachHint(t *testing.T) {
	inputs, err := inputConversion{cacheBreakpoints: true}.inputContent(content.Content{
		&content.CacheHint{Duration: "short"},
		&content.ImageURL{URL: "https://example.com/a.png"},
		&content.CacheHint{Duration: "short"},
		&content.DocumentURL{URL: "https://example.com/report.pdf"},
		&content.CacheHint{Duration: "long"},
		&content.Text{Text: "after"},
	})
	require.NoError(t, err)
	encoded, err := json.Marshal(inputs)
	require.NoError(t, err)
	assert.JSONEq(t, `[
		{"type":"input_image","image_url":"https://example.com/a.png","detail":"auto","prompt_cache_breakpoint":{"mode":"explicit"}},
		{"type":"input_file","filename":"document.pdf","file_url":"https://example.com/report.pdf","prompt_cache_breakpoint":{"mode":"explicit","ttl":"12h"}},
		{"type":"input_text","text":"after"}
	]`, string(encoded))
}

// With breakpoints a plain-text system prompt still goes in a system item:
// top-level instructions cannot carry a breakpoint, and models from GPT-6.2 on
// never cache them. Without breakpoints it stays in instructions.
func TestResponsesAPI_PromptCacheBreakpointsKeepSystemPromptOutOfInstructions(t *testing.T) {
	for _, tc := range []struct {
		api              *ResponsesAPI
		wantInstructions bool
	}{
		{NewResponsesAPI("", "gpt-6").WithPromptCacheBreakpoints(), false},
		{NewResponsesAPI("", "gpt-5.5"), true},
	} {
		var body map[string]any
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"type\":\"response.completed\"}\n\n"))
		}))
		stream := tc.api.WithEndpoint(ts.URL, "Test").Generate(context.Background(), content.FromText("sys"), []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
		for range stream.Iter() {
		}
		ts.Close()
		require.NoError(t, stream.Err())
		if tc.wantInstructions {
			assert.Equal(t, "sys", body["instructions"])
			continue
		}
		assert.NotContains(t, body, "instructions")
		first, err := json.Marshal(body["input"].([]any)[0])
		require.NoError(t, err)
		assert.JSONEq(t, `{"type":"message","role":"system","content":[{"type":"input_text","text":"sys"}]}`, string(first))
	}
}

// Each request of a conversation must start with the input items of the one
// before, byte for byte. OpenAI reads from cache only a prefix it stored, and
// judging by cache reads a breakpoint is part of the item it marks: a request
// that cleared the system prompt's second breakpoint read only up to its first
// (ISS-3099).
func TestResponsesAPI_PromptCacheBreakpointsKeepEachRequestAPrefixOfTheNext(t *testing.T) {
	hint := &content.CacheHint{Duration: "short"}
	withHint := func(c content.Content) content.Content {
		return append(slices.Clone(c), hint)
	}
	// editorRequest hints history as Builder's editor does: on the last user
	// message and at the end of the last message, so that hint moves on with
	// every turn.
	editorRequest := func(history []llms.Message) []llms.Message {
		request := slices.Clone(history)
		for i := len(request) - 1; i >= 0; i-- {
			if request[i].Role == "user" {
				request[i].Content = withHint(request[i].Content)
				break
			}
		}
		last := &request[len(request)-1]
		if _, hinted := last.Content[len(last.Content)-1].(*content.CacheHint); !hinted {
			last.Content = withHint(last.Content)
		}
		return request
	}
	// everyUserMessageRequest hints each user message, so each turn adds a
	// breakpoint.
	everyUserMessageRequest := func(history []llms.Message) []llms.Message {
		request := slices.Clone(history)
		for i := range request {
			if request[i].Role == "user" {
				request[i].Content = withHint(request[i].Content)
			}
		}
		return request
	}

	task := llms.Message{Role: "user", Content: content.FromText("build the widget")}
	toolTurn := func(id string, result content.Content) []llms.Message {
		return []llms.Message{
			{Role: "assistant", ToolCalls: []llms.ToolCall{{ID: id, Name: "preview", Arguments: json.RawMessage(`{}`)}}},
			{Role: "tool", ToolCallID: id, Content: result},
		}
	}
	rendered := content.FromText("rendered")
	screenshots := content.Content{&content.Text{Text: "rendered"}, &content.ImageURL{URL: "https://example.com/widget.png"}}
	// A widget build looks at its screenshots between two text-only results.
	beforeLook := append([]llms.Message{task}, toolTurn("call_1", rendered)...)
	look := append(slices.Clone(beforeLook), toolTurn("call_2", screenshots)...)
	afterLook := append(slices.Clone(look), toolTurn("call_3", rendered)...)
	widgetBuild := [][]llms.Message{editorRequest(beforeLook), editorRequest(look), editorRequest(afterLook)}

	reply := llms.Message{Role: "assistant", Content: content.FromText("done")}
	firstChange := append([]llms.Message{task}, reply, llms.Message{Role: "user", Content: content.FromText("make it blue")})
	secondChange := append(slices.Clone(firstChange), reply, llms.Message{Role: "user", Content: content.FromText("and larger")})
	chat := [][]llms.Message{everyUserMessageRequest([]llms.Message{task}), everyUserMessageRequest(firstChange), everyUserMessageRequest(secondChange)}

	oneSystemHint := content.Content{&content.Text{Text: "shared instructions"}, hint, &content.Text{Text: "this build's details"}}
	twoSystemHints := content.Content{
		&content.Text{Text: "shared instructions"}, hint,
		&content.Text{Text: "shared components"}, hint,
		&content.Text{Text: "this build's details"},
	}

	// marked lists the blocks of input that carry a breakpoint, by text or
	// image URL.
	marked := func(t *testing.T, input []json.RawMessage) []string {
		var blocks []string
		for _, raw := range input {
			var item struct {
				Content []struct {
					Text                  string          `json:"text"`
					ImageURL              string          `json:"image_url"`
					PromptCacheBreakpoint json.RawMessage `json:"prompt_cache_breakpoint"`
				} `json:"content"`
			}
			require.NoError(t, json.Unmarshal(raw, &item))
			for _, block := range item.Content {
				if block.PromptCacheBreakpoint != nil {
					blocks = append(blocks, block.Text+block.ImageURL)
				}
			}
		}
		return blocks
	}

	for _, tc := range []struct {
		name         string
		systemPrompt content.Content
		requests     [][]llms.Message
		// wantMarked is what each request marks, so that a layout wrong the
		// same way on every request fails too.
		wantMarked []string
	}{
		// A tool result's hint marks nothing on its images either, so they
		// keep their bytes when the hint moves on.
		{"tool result images below the cap", oneSystemHint, widgetBuild,
			[]string{"shared instructions", "build the widget"}},
		// Nor do they take a fourth breakpoint that pushes one out of the
		// system prompt.
		{"tool result images at the cap", twoSystemHints, widgetBuild,
			[]string{"shared instructions", "shared components", "build the widget"}},
		// Past the cap the request's newest breakpoint goes, which no earlier
		// request carried.
		{"a breakpoint past the cap", twoSystemHints, chat,
			[]string{"shared instructions", "shared components", "build the widget"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var previous []json.RawMessage
			for i, messages := range tc.requests {
				var body struct {
					Input []json.RawMessage `json:"input"`
				}
				require.NoError(t, json.Unmarshal(generateCapturingRequest(t, NewResponsesAPI("", "gpt-6").WithPromptCacheBreakpoints(), tc.systemPrompt, messages), &body))
				assert.Equal(t, tc.wantMarked, marked(t, body.Input), "request %d", i+1)
				require.GreaterOrEqual(t, len(body.Input), len(previous))
				for j := range previous {
					assert.Equal(t, string(previous[j]), string(body.Input[j]), "request %d changed input item %d", i+1, j)
				}
				previous = body.Input
			}
		})
	}
}

// Past maxPromptCacheBreakpoints a request keeps its first breakpoints and
// clears the newest. While a caller's hints only accumulate, an earlier
// request of the conversation carried the first ones, so clearing one would
// change its item; the newest are new in this request. OpenAI would skip the
// earliest instead.
func TestLimitPromptCacheBreakpoints_KeepsTheFirst(t *testing.T) {
	hint := &content.CacheHint{Duration: "short"}
	conversion := inputConversion{cacheBreakpoints: true}
	for _, tc := range []struct {
		name               string
		system, user, want []string
	}{
		{"conversation past the cap", []string{"s1", "s2"}, []string{"u1", "u2", "u3"}, []string{"s1", "s2", "u1"}},
		// This case clears a breakpoint in the system prompt, so it is the
		// one that checks its own input is copied before the change.
		{"system prompt past the cap", []string{"s1", "s2", "s3", "s4"}, []string{"u1"}, []string{"s1", "s2", "s3"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var systemPrompt content.Content
			for _, text := range tc.system {
				systemPrompt = append(systemPrompt, &content.Text{Text: text}, hint)
			}
			_, input, err := conversion.systemPromptInput(systemPrompt)
			require.NoError(t, err)
			systemContent := input[0].(InputMessage).Content
			for _, text := range tc.user {
				items, err := convertMessageToInput(llms.Message{Role: "user", Content: content.Content{&content.Text{Text: text}, hint}}, conversion)
				require.NoError(t, err)
				input = append(input, items...)
			}

			limitPromptCacheBreakpoints(input)

			var kept []string
			for _, item := range input {
				for _, block := range item.(InputMessage).Content {
					if text := block.(InputText); text.PromptCacheBreakpoint != nil {
						kept = append(kept, text.Text)
					}
				}
			}
			assert.Equal(t, tc.want, kept)
			for _, block := range systemContent {
				assert.NotNil(t, block.(InputText).PromptCacheBreakpoint,
					"the system prompt's own input, which a WebSocket retry reuses, keeps its breakpoints")
			}
		})
	}
}
