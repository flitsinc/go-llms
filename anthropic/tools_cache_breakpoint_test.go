package anthropic

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// cacheBreakpointToolbox has three tools; get_time is last.
func cacheBreakpointToolbox() *tools.Toolbox {
	var boxed []tools.Tool
	for _, name := range []string{"get_weather", "get_news", "get_time"} {
		schema := tools.FunctionSchema{Name: name, Description: name, Parameters: tools.ValueSchema{Type: "object"}}
		boxed = append(boxed, tools.External(name, &schema, func(tools.Runner, json.RawMessage) tools.Result {
			return tools.SuccessFromString("ok")
		}))
	}
	return tools.Box(boxed...)
}

// generateRequestBody runs one request against a local server and returns the
// JSON body it received.
func generateRequestBody(t *testing.T, m *Model, system content.Content, messages []llms.Message, toolbox *tools.Toolbox) map[string]json.RawMessage {
	t.Helper()
	var body map[string]json.RawMessage
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\"}}\n\n"))
		_, _ = w.Write([]byte("data: {\"type\":\"message_stop\"}\n\n"))
	}))
	defer ts.Close()

	stream := m.WithEndpoint(ts.URL, "Test").Generate(context.Background(), system, messages, toolbox, nil)
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())
	return body
}

// toolCacheControls returns each sent tool's name and its cache_control, or
// "" when it has none.
func toolCacheControls(t *testing.T, body map[string]json.RawMessage) [][2]string {
	t.Helper()
	var sent []struct {
		Name         string          `json:"name"`
		CacheControl json.RawMessage `json:"cache_control"`
	}
	require.NoError(t, json.Unmarshal(body["tools"], &sent))
	var got [][2]string
	for _, tool := range sent {
		got = append(got, [2]string{tool.Name, string(tool.CacheControl)})
	}
	return got
}

func hinted(text, duration string) content.Content {
	return content.Content{&content.Text{Text: text}, &content.CacheHint{Duration: duration}}
}

// The shape a task Manager sends: a long hint after the shared system prompt
// and a short one on the latest message. The last tool carries a copy of the
// first hint, and only the last tool is marked.
func TestToolsCacheBreakpoint_MarksTheLastTool(t *testing.T) {
	body := generateRequestBody(t,
		New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
		hinted("shared instructions", "long"),
		[]llms.Message{{Role: "user", Content: hinted("hi", "short")}},
		cacheBreakpointToolbox(),
	)

	assert.JSONEq(t, `[
		{"name":"get_weather","description":"get_weather","input_schema":{"type":"object"}},
		{"name":"get_news","description":"get_news","input_schema":{"type":"object"}},
		{"name":"get_time","description":"get_time","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral","ttl":"1h"}}
	]`, string(body["tools"]))
	// The hints the request already had stay where they were.
	assert.JSONEq(t, `[{"type":"text","text":"shared instructions","cache_control":{"type":"ephemeral","ttl":"1h"}}]`, string(body["system"]))
	assert.JSONEq(t, `[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral","ttl":"5m"}}]}]`, string(body["messages"]))
}

// The tools marker is the first breakpoint in the request, so it takes the
// first hint's TTL: a shorter one would come before a longer one, which
// Anthropic refuses, and a longer one would pay the longer write price.
func TestToolsCacheBreakpoint_CopiesTheFirstHint(t *testing.T) {
	for _, tc := range []struct {
		name     string
		system   content.Content
		messages []llms.Message
		want     string
	}{
		{
			name:     "long system hint",
			system:   hinted("shared", "long"),
			messages: []llms.Message{{Role: "user", Content: hinted("hi", "short")}},
			want:     `{"type":"ephemeral","ttl":"1h"}`,
		},
		{
			name:     "short system hint",
			system:   hinted("shared", "short"),
			messages: []llms.Message{{Role: "user", Content: hinted("hi", "short")}},
			want:     `{"type":"ephemeral","ttl":"5m"}`,
		},
		{
			name:     "hint without a duration",
			system:   hinted("shared", ""),
			messages: []llms.Message{{Role: "user", Content: content.FromText("hi")}},
			want:     `{"type":"ephemeral"}`,
		},
		{
			name:   "first hint in a message",
			system: content.FromText("shared"),
			messages: []llms.Message{
				{Role: "user", Content: hinted("hi", "long")},
				{Role: "assistant", Content: content.FromText("hello")},
				{Role: "user", Content: hinted("again", "short")},
			},
			want: `{"type":"ephemeral","ttl":"1h"}`,
		},
		{
			name:   "first hint on a tool result",
			system: content.FromText("shared"),
			messages: []llms.Message{
				{Role: "user", Content: content.FromText("hi")},
				{Role: "assistant", ToolCalls: []llms.ToolCall{{ID: "call_1", Name: "get_time", Arguments: json.RawMessage(`{}`)}}},
				{Role: "tool", ToolCallID: "call_1", Content: hinted("noon", "short")},
			},
			want: `{"type":"ephemeral","ttl":"5m"}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := generateRequestBody(t, New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(), tc.system, tc.messages, cacheBreakpointToolbox())
			got := toolCacheControls(t, body)
			require.Len(t, got, 3)
			assert.Equal(t, "get_time", got[2][0])
			assert.JSONEq(t, tc.want, got[2][1])
			assert.Empty(t, got[0][1])
			assert.Empty(t, got[1][1])
		})
	}
}

// Anthropic refuses a request with a fifth breakpoint, so the tools get one
// only while the request has fewer than four.
func TestToolsCacheBreakpoint_LeavesToolsBareAtFourBreakpoints(t *testing.T) {
	threeHints := []llms.Message{
		{Role: "user", Content: hinted("first", "long")},
		{Role: "assistant", Content: content.FromText("ok")},
		{Role: "user", Content: content.Content{
			&content.Text{Text: "second"}, &content.CacheHint{Duration: "short"},
			&content.Text{Text: "third"}, &content.CacheHint{Duration: "short"},
		}},
	}
	for _, tc := range []struct {
		name       string
		model      *Model
		system     content.Content
		wantMarked bool
	}{
		{
			name:       "three hints",
			model:      New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
			system:     content.FromText("shared"),
			wantMarked: true,
		},
		{
			name:   "four hints",
			model:  New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
			system: hinted("shared", "long"),
		},
		{
			name: "three hints and top-level automatic caching",
			model: New("key", "claude-opus-4-8").WithToolsCacheBreakpoint().
				WithCustomPayloadValue("cache_control", map[string]any{"type": "ephemeral"}),
			system: content.FromText("shared"),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := generateRequestBody(t, tc.model, tc.system, threeHints, cacheBreakpointToolbox())
			got := toolCacheControls(t, body)
			require.Len(t, got, 3)
			if tc.wantMarked {
				assert.JSONEq(t, `{"type":"ephemeral","ttl":"1h"}`, got[2][1])
			} else {
				assert.NotContains(t, string(body["tools"]), "cache_control")
			}
		})
	}
}

// A request that asks for no caching stays uncached, and without the option
// the tools are never marked.
func TestToolsCacheBreakpoint_NeedsAHintAndTheOption(t *testing.T) {
	for _, tc := range []struct {
		name   string
		model  *Model
		system content.Content
	}{
		{"no cache hint", New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(), content.FromText("shared")},
		{"option off", New("key", "claude-opus-4-8"), hinted("shared", "long")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := generateRequestBody(t, tc.model, tc.system, []llms.Message{{Role: "user", Content: content.FromText("hi")}}, cacheBreakpointToolbox())
			require.Len(t, toolCacheControls(t, body), 3)
			assert.NotContains(t, string(body["tools"]), "cache_control")
		})
	}
}

// The marker goes on the last tool the request sends, after the toolbox's
// Choice has filtered the list.
func TestToolsCacheBreakpoint_MarksTheLastToolSent(t *testing.T) {
	for _, tc := range []struct {
		name   string
		choice tools.Choice
		want   []string
	}{
		{"allow only", tools.AllowOnly("get_news", "get_weather"), []string{"get_weather", "get_news"}},
		{"allow only one", tools.AllowOnly("get_weather"), []string{"get_weather"}},
		{"require one of several", tools.RequireOneOf("get_weather", "get_news"), []string{"get_weather", "get_news"}},
		{"require a single tool keeps the list", tools.RequireOneOf("get_weather"), []string{"get_weather", "get_news", "get_time"}},
		{"allow none keeps the list", tools.AllowOnly(), []string{"get_weather", "get_news", "get_time"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			toolbox := cacheBreakpointToolbox()
			toolbox.Choice = tc.choice
			body := generateRequestBody(t,
				New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
				hinted("shared", "long"),
				[]llms.Message{{Role: "user", Content: content.FromText("hi")}},
				toolbox,
			)
			got := toolCacheControls(t, body)
			require.Len(t, got, len(tc.want))
			for i, name := range tc.want {
				assert.Equal(t, name, got[i][0])
				if i == len(tc.want)-1 {
					assert.JSONEq(t, `{"type":"ephemeral","ttl":"1h"}`, got[i][1])
				} else {
					assert.Empty(t, got[i][1])
				}
			}
		})
	}
}
