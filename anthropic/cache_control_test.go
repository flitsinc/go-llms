package anthropic

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestToolResultCacheControl(t *testing.T) {
	for _, tc := range []struct {
		name       string
		content    content.Content
		wantTTL    string
		wantBlocks int
	}{
		{
			name:       "text",
			content:    content.Content{&content.Text{Text: "result"}, &content.CacheHint{Duration: "short"}},
			wantTTL:    "5m",
			wantBlocks: 1,
		},
		{
			name: "mixed content with multiple hints",
			content: content.Content{
				&content.JSON{Data: []byte(`{"ok":true}`)},
				&content.CacheHint{Duration: "short"},
				&content.ImageURL{URL: "data:image/png;base64,aW1hZ2U="},
				&content.CacheHint{Duration: "long"},
			},
			wantTTL:    "1h",
			wantBlocks: 2,
		},
		{
			name:    "empty text",
			content: content.Content{&content.Text{Text: " "}, &content.CacheHint{Duration: "short"}},
			wantTTL: "5m",
		},
		{
			name:    "hint only",
			content: content.Content{&content.CacheHint{Duration: "long"}},
			wantTTL: "1h",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			original := append(content.Content(nil), tc.content...)
			msg, err := messageFromLLM(llms.Message{Role: "tool", ToolCallID: "tool_1", Content: tc.content, IsError: true})
			require.NoError(t, err)
			assert.Equal(t, "user", msg.Role)
			require.Len(t, msg.Content, 1)
			result := msg.Content[0]
			assert.Equal(t, "tool_result", result.Type)
			assert.Equal(t, "tool_1", result.ToolUseID)
			assert.True(t, result.IsError)
			assert.Equal(t, &CacheControl{Type: "ephemeral", TTL: tc.wantTTL}, result.CacheControl)
			require.Len(t, result.Content, tc.wantBlocks)
			for _, block := range result.Content {
				assert.Nil(t, block.CacheControl, "tool result sub-content is not cacheable")
			}
			assert.Equal(t, original, tc.content, "serialization must not change the caller's history")
		})
	}
}

func TestToolResultWithoutCacheHint(t *testing.T) {
	msg, err := messageFromLLM(llms.Message{Role: "tool", ToolCallID: "tool_1", Content: content.FromText("result")})
	require.NoError(t, err)
	require.Len(t, msg.Content, 1)
	assert.Nil(t, msg.Content[0].CacheControl)
	require.Len(t, msg.Content[0].Content, 1)
	assert.Equal(t, "result", msg.Content[0].Content[0].Text)
}

func TestUserCacheHintsRemainOnIndividualBlocks(t *testing.T) {
	msg, err := messageFromLLM(llms.Message{Role: "user", Content: content.Content{
		&content.Text{Text: "static"}, &content.CacheHint{Duration: "long"},
		&content.Text{Text: "dynamic"}, &content.CacheHint{Duration: "short"},
	}})
	require.NoError(t, err)
	require.Len(t, msg.Content, 2)
	assert.Equal(t, &CacheControl{Type: "ephemeral", TTL: "1h"}, msg.Content[0].CacheControl)
	assert.Equal(t, &CacheControl{Type: "ephemeral", TTL: "5m"}, msg.Content[1].CacheControl)
}

// Markers as a request sends them.
const (
	longMarker  = `{"type":"ephemeral","ttl":"1h"}`
	shortMarker = `{"type":"ephemeral","ttl":"5m"}`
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

// sentTool is a tool as the request sent it: its name and its cache_control
// JSON, or "" when it has none.
type sentTool struct {
	Name         string
	CacheControl string
}

func sentTools(t *testing.T, req capturedRequest) []sentTool {
	t.Helper()
	var sent []struct {
		Name         string          `json:"name"`
		CacheControl json.RawMessage `json:"cache_control"`
	}
	require.NoError(t, json.Unmarshal(req.Body["tools"], &sent))
	got := make([]sentTool, 0, len(sent))
	for _, tool := range sent {
		got = append(got, sentTool{Name: tool.Name, CacheControl: string(tool.CacheControl)})
	}
	return got
}

// allToolsLastMarked is cacheBreakpointToolbox as sent with marker on its
// last tool; "" leaves every tool bare.
func allToolsLastMarked(marker string) []sentTool {
	return []sentTool{{"get_weather", ""}, {"get_news", ""}, {"get_time", marker}}
}

func hinted(text, duration string) content.Content {
	return content.Content{&content.Text{Text: text}, &content.CacheHint{Duration: duration}}
}

// The shape a task Manager sends: a long hint after the shared system prompt
// and a short one on the latest message. The last tool carries a copy of the
// first hint, and only the last tool is marked.
func TestToolsCacheBreakpoint_MarksTheLastTool(t *testing.T) {
	req := captureGenerate(t,
		New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
		hinted("shared instructions", "long"),
		[]llms.Message{{Role: "user", Content: hinted("hi", "short")}},
		cacheBreakpointToolbox(),
	)

	assert.JSONEq(t, `[
		{"name":"get_weather","description":"get_weather","input_schema":{"type":"object"}},
		{"name":"get_news","description":"get_news","input_schema":{"type":"object"}},
		{"name":"get_time","description":"get_time","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral","ttl":"1h"}}
	]`, string(req.Body["tools"]))
	// The hints the request already had stay where they were.
	assert.JSONEq(t, `[{"type":"text","text":"shared instructions","cache_control":{"type":"ephemeral","ttl":"1h"}}]`, string(req.Body["system"]))
	assert.JSONEq(t, `[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral","ttl":"5m"}}]}]`, string(req.Body["messages"]))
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
			want:     longMarker,
		},
		{
			name:     "short system hint",
			system:   hinted("shared", "short"),
			messages: []llms.Message{{Role: "user", Content: hinted("hi", "short")}},
			want:     shortMarker,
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
			want: longMarker,
		},
		{
			name:   "first hint on a tool result",
			system: content.FromText("shared"),
			messages: []llms.Message{
				{Role: "user", Content: content.FromText("hi")},
				{Role: "assistant", ToolCalls: []llms.ToolCall{{ID: "call_1", Name: "get_time", Arguments: json.RawMessage(`{}`)}}},
				{Role: "tool", ToolCallID: "call_1", Content: hinted("noon", "short")},
			},
			want: shortMarker,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := captureGenerate(t, New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(), tc.system, tc.messages, cacheBreakpointToolbox())
			assert.Equal(t, allToolsLastMarked(tc.want), sentTools(t, req))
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
		name   string
		model  *Model
		system content.Content
		want   string
	}{
		{
			name:   "three hints",
			model:  New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
			system: content.FromText("shared"),
			want:   longMarker,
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
			req := captureGenerate(t, tc.model, tc.system, threeHints, cacheBreakpointToolbox())
			assert.Equal(t, allToolsLastMarked(tc.want), sentTools(t, req))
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
			req := captureGenerate(t, tc.model, tc.system, []llms.Message{{Role: "user", Content: content.FromText("hi")}}, cacheBreakpointToolbox())
			assert.Equal(t, allToolsLastMarked(""), sentTools(t, req))
		})
	}
}

// A toolbox without tools leaves nothing to mark, and the request still goes
// out.
func TestToolsCacheBreakpoint_EmptyToolbox(t *testing.T) {
	req := captureGenerate(t,
		New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
		hinted("shared", "long"),
		[]llms.Message{{Role: "user", Content: content.FromText("hi")}},
		tools.Box(),
	)
	assert.JSONEq(t, `[]`, string(req.Body["tools"]))
}

// The marker goes on the last tool the request sends, after the toolbox's
// Choice has filtered the list.
func TestToolsCacheBreakpoint_MarksTheLastToolSent(t *testing.T) {
	for _, tc := range []struct {
		name   string
		choice tools.Choice
		want   []sentTool
	}{
		{"allow only", tools.AllowOnly("get_news", "get_weather"), []sentTool{{"get_weather", ""}, {"get_news", longMarker}}},
		{"allow only one", tools.AllowOnly("get_weather"), []sentTool{{"get_weather", longMarker}}},
		{"require one of several", tools.RequireOneOf("get_weather", "get_news"), []sentTool{{"get_weather", ""}, {"get_news", longMarker}}},
		{"require a single tool keeps the list", tools.RequireOneOf("get_weather"), allToolsLastMarked(longMarker)},
		{"allow none keeps the list", tools.AllowOnly(), allToolsLastMarked(longMarker)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			toolbox := cacheBreakpointToolbox()
			toolbox.Choice = tc.choice
			req := captureGenerate(t,
				New("key", "claude-opus-4-8").WithToolsCacheBreakpoint(),
				hinted("shared", "long"),
				[]llms.Message{{Role: "user", Content: content.FromText("hi")}},
				toolbox,
			)
			assert.Equal(t, tc.want, sentTools(t, req))
		})
	}
}

// sentLifetimes is the cache_control TTL of each block a request sent, "-" for
// a block without one: its tools | its system prompt | its messages.
func sentLifetimes(t *testing.T, req capturedRequest) string {
	t.Helper()
	type blocks []struct {
		CacheControl *CacheControl `json:"cache_control"`
	}
	lifetimes := func(sent blocks) string {
		var ttls []string
		for _, block := range sent {
			if block.CacheControl == nil {
				ttls = append(ttls, "-")
			} else {
				ttls = append(ttls, block.CacheControl.TTL)
			}
		}
		return strings.Join(ttls, " ")
	}
	var sent struct {
		Tools, System blocks
		Messages      []struct{ Content blocks }
	}
	body, err := json.Marshal(req.Body)
	require.NoError(t, err)
	require.NoError(t, json.Unmarshal(body, &sent))
	var messages blocks
	for _, msg := range sent.Messages {
		messages = append(messages, msg.Content...)
	}
	return lifetimes(sent.Tools) + " | " + lifetimes(sent.System) + " | " + lifetimes(messages)
}

// A request that can compact caches its system prompt to the end, within
// Anthropic's four breakpoints and without costing the tools theirs.
func TestContextCompaction_CachesTheWholeSystemPrompt(t *testing.T) {
	short, long, tail := hinted("shared", "short"), hinted("shared", "long"), content.FromText("own")
	box := cacheBreakpointToolbox()
	unhinted := []llms.Message{{Role: "user", Content: content.FromText("hi")}}
	asked := []llms.Message{{Role: "user", Content: hinted("hi", "short")}}
	looped := append(slices.Clone(asked),
		llms.Message{Role: "assistant", ToolCalls: []llms.ToolCall{{ID: "call_1", Name: "get_time", Arguments: json.RawMessage(`{}`)}}},
		llms.Message{Role: "tool", ToolCallID: "call_1", Content: hinted("noon", "short")},
	)

	for _, tc := range []struct {
		name     string
		toolbox  *tools.Toolbox
		system   content.Content
		messages []llms.Message
		without  string // sentLifetimes when the request cannot compact
		with     string // and when it can
	}{
		{"one system and one message hint: the end gets the message hint's lifetime", box, slices.Concat(long, tail), asked, "- - 1h | 1h - | 5m", "- - 1h | 1h 5m | 5m"},
		{"no system and two message hints: the end gets the free breakpoint", box, tail, looped, "- - 5m | - | 5m - 5m", "- - 5m | 5m | 5m - 5m"},
		{"one system and two message hints: the first message hint moves", box, slices.Concat(short, tail), looped, "- - 5m | 5m - | 5m - 5m", "- - 5m | 5m 5m | - - 5m"},
		{"two system and two message hints: the first message hint moves", box, slices.Concat(long, long, tail), looped, "- - - | 1h 1h - | 5m - 5m", "- - - | 1h 1h 5m | - - 5m"},
		{"two system hints and one message hint: the message hint stays", box, slices.Concat(short, short, tail), asked, "- - 5m | 5m 5m - | 5m", "- - 5m | 5m 5m - | 5m"},
		{"no tools: the end gets the breakpoint they would have had", nil, slices.Concat(short, tail), looped, " | 5m - | 5m - 5m", " | 5m 5m | 5m - 5m"},
		{"a system prompt that ends in a hint is unchanged", box, slices.Concat(short, short), looped, "- - - | 5m 5m | 5m - 5m", "- - - | 5m 5m | 5m - 5m"},
		{"a request without a system prompt is unchanged", box, nil, asked, "- - 5m |  | 5m", "- - 5m |  | 5m"},
		{"messages without a hint stay uncached", box, slices.Concat(short, tail), unhinted, "- - 5m | 5m - | -", "- - 5m | 5m - | -"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := New("key", "claude-opus-4-8").WithToolsCacheBreakpoint()
			assert.Equal(t, tc.without, sentLifetimes(t, captureGenerate(t, model, tc.system, tc.messages, tc.toolbox)))
			model.WithContextCompaction(ContextCompaction{TriggerInputTokens: 100_000})
			assert.Equal(t, tc.with, sentLifetimes(t, captureGenerate(t, model, tc.system, tc.messages, tc.toolbox)))
		})
	}
}
