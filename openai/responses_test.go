package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/coder/websocket"
	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Test that reasoning summary events stream deltas via Thought() and aggregate full text in Message().
func TestResponsesStream_ReasoningSummaries_DeltaAndAggregate(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created"}`,
		`data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"r_1"}}`,
		`data: {"type":"response.reasoning_summary_part.added","part":{"type":"summary_text","text":"Hello"},"item_id":"r_1"}`,
		`data: {"type":"response.reasoning_summary_text.delta","delta":" world","item_id":"r_1"}`,
		`data: {"type":"response.reasoning_summary_text.done","text":"Hello world","item_id":"r_1"}`,
		`data: {"type":"response.completed"}`,
		"",
	}, "\n")

	stream := &ResponsesStream{ctx: context.Background(), model: "gpt-5", stream: strings.NewReader(sse)}

	var deltas []string
	for yield := range stream.Iter() {
		switch yield {
		case llms.StreamStatusThinking:
			deltas = append(deltas, stream.Thought().Text)
		}
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	// Expect three deltas: initial empty (from output_item.added), "Hello", then " world"
	if len(deltas) != 3 {
		t.Fatalf("expected 3 thinking deltas, got %d (%v)", len(deltas), deltas)
	}
	if deltas[0] != "" {
		t.Fatalf("expected first delta '' (initial reasoning), got %q", deltas[0])
	}
	if deltas[1] != "Hello" {
		t.Fatalf("expected second delta 'Hello', got %q", deltas[1])
	}
	if deltas[2] != " world" {
		t.Fatalf("expected third delta ' world', got %q", deltas[2])
	}

	// Verify the aggregated thought in the final message content is full text
	msg := stream.Message()
	var found *content.Thought
	for _, it := range msg.Content {
		if th, ok := it.(*content.Thought); ok && th.ID == "r_1" {
			found = th
			break
		}
	}
	if found == nil {
		t.Fatalf("expected aggregated thought with ID r_1 in message content")
	}
	if got := found.Text; got != "Hello world" {
		t.Fatalf("expected aggregated text 'Hello world', got %q", got)
	}
	if !found.Summary {
		t.Fatalf("expected aggregated thought to be marked as summary")
	}
}

func TestResponsesStream_ReasoningSummaryDoneWithoutDeltas(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created"}`,
		`data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"r_done_only"},"output_index":0}`,
		`data: {"type":"response.reasoning_summary_text.done","item_id":"r_done_only","text":"Final reasoning summary."}`,
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"r_done_only","summary":[{"type":"summary_text","text":"Final reasoning summary."}]},"output_index":0}`,
		`data: {"type":"response.completed"}`,
		"",
	}, "\n")

	stream := &ResponsesStream{ctx: context.Background(), model: "gpt-5", stream: strings.NewReader(sse)}

	var thinkingDone int
	for status := range stream.Iter() {
		if status == llms.StreamStatusThinkingDone {
			thinkingDone++
		}
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}
	if thinkingDone != 1 {
		t.Fatalf("expected 1 thinking done event, got %d", thinkingDone)
	}

	msg := stream.Message()
	var summary *content.Thought
	for _, it := range msg.Content {
		if th, ok := it.(*content.Thought); ok && th.ID == "r_done_only" {
			summary = th
			break
		}
	}
	if summary == nil {
		t.Fatalf("expected reasoning thought for r_done_only")
	}
	if summary.Text != "Final reasoning summary." {
		t.Fatalf("expected reasoning text to match done payload, got %q", summary.Text)
	}
	if !summary.Summary {
		t.Fatalf("expected reasoning thought to be marked summary")
	}
}

func TestResponsesAPI_ErrorMetadata(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{
			"error": {
				"code": 400,
				"message": "Provider returned error",
				"type": "invalid_request_error",
				"metadata": {
					"provider_name": "Anthropic",
					"raw": {"error": {"type": "invalid_request_error", "message": "prompt is too long"}}
				}
			}
		}`))
	}))
	defer ts.Close()

	stream := NewResponsesAPI("", "gpt-5").WithEndpoint(ts.URL, "Test").Generate(context.Background(), nil, nil, nil, nil)

	var httpErr *llms.HTTPError
	require.True(t, errors.As(stream.Err(), &httpErr))
	assert.Equal(t, http.StatusBadRequest, httpErr.StatusCode)
	assert.Equal(t, "400", httpErr.ErrorCode)
	assert.Equal(t, "invalid_request_error", httpErr.ErrorType)
	assert.Equal(t, "Anthropic", httpErr.Metadata.ProviderName)
	assert.Equal(t, "invalid_request_error", httpErr.Metadata.RawErrorType)
	assert.Equal(t, "prompt is too long", httpErr.Metadata.RawErrorMessage)
}

func TestResponsesStream_ReasoningOutputDoneSummaryFallback(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created"}`,
		`data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"r_done_only"},"output_index":0}`,
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"r_done_only","summary":[{"type":"summary_text","text":"Summary from output item."}]},"output_index":0}`,
		`data: {"type":"response.completed"}`,
		"",
	}, "\n")

	stream := &ResponsesStream{ctx: context.Background(), model: "gpt-5", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	msg := stream.Message()
	var summary *content.Thought
	for _, it := range msg.Content {
		if th, ok := it.(*content.Thought); ok && th.ID == "r_done_only" {
			summary = th
			break
		}
	}
	if summary == nil {
		t.Fatalf("expected reasoning thought for r_done_only")
	}
	if summary.Text != "Summary from output item." {
		t.Fatalf("expected reasoning text to come from output item, got %q", summary.Text)
	}
	if !summary.Summary {
		t.Fatalf("expected reasoning thought to be marked summary")
	}
}

// Test that reasoning without summary text still emits Thinking + ThinkingDone
// so callers always see the reasoning ID for round-tripping with OpenAI.
func TestResponsesStream_ReasoningWithoutSummary(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created"}`,
		`data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_nosummary"},"output_index":0}`,
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_nosummary","summary":[]},"output_index":0}`,
		`data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_123","name":"test_tool","call_id":"call_1","arguments":"{}"},"output_index":1}`,
		`data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc_123","name":"test_tool","call_id":"call_1","arguments":"{}"},"output_index":1}`,
		`data: {"type":"response.completed"}`,
		"",
	}, "\n")

	stream := &ResponsesStream{ctx: context.Background(), model: "gpt-5", stream: strings.NewReader(sse)}

	var thinkingCount, thinkingDoneCount int
	for status := range stream.Iter() {
		switch status {
		case llms.StreamStatusThinking:
			thinkingCount++
		case llms.StreamStatusThinkingDone:
			thinkingDoneCount++
		}
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	if thinkingCount != 1 {
		t.Fatalf("expected 1 thinking event (from output_item.added), got %d", thinkingCount)
	}
	if thinkingDoneCount != 1 {
		t.Fatalf("expected 1 thinking done event (from output_item.done), got %d", thinkingDoneCount)
	}

	// Verify the thought exists in the message with the ID
	msg := stream.Message()
	var found *content.Thought
	for _, it := range msg.Content {
		if th, ok := it.(*content.Thought); ok && th.ID == "rs_nosummary" {
			found = th
			break
		}
	}
	if found == nil {
		t.Fatalf("expected thought with ID rs_nosummary in message content")
	}
	if !found.Summary {
		t.Fatalf("expected thought to be marked as summary")
	}
}

// Test that assistant history conversion uses output_text and includes reasoning summary as full text.
func TestConvertMessageToInput_AssistantReasoningAndOutput(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Thought{ID: "r_99", Text: "Concise internal reasoning summary.", Summary: true},
			&content.Text{Text: "Final answer."},
		},
	}

	inputs, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("convertMessageToInput returned error: %v", err)
	}
	if len(inputs) == 0 {
		t.Fatalf("expected non-empty inputs")
	}

	var haveOutputMessage bool
	var haveReasoning bool
	for _, in := range inputs {
		switch v := in.(type) {
		case OutputMessage:
			haveOutputMessage = true
			if v.Role != "assistant" {
				t.Fatalf("expected OutputMessage role 'assistant', got %q", v.Role)
			}
			if len(v.Content) == 0 {
				t.Fatalf("expected OutputMessage to have content")
			}
			// Ensure content items are output_text
			if ot, ok := v.Content[0].(OutputText); !ok || ot.Type != "output_text" || ot.Text == "" {
				t.Fatalf("expected first content to be OutputText with non-empty text, got %#v", v.Content[0])
			}
		case Reasoning:
			haveReasoning = true
			if v.ID != "r_99" {
				t.Fatalf("expected reasoning ID 'r_99', got %q", v.ID)
			}
			if len(v.Summary) == 0 || v.Summary[0].Text != "Concise internal reasoning summary." {
				t.Fatalf("expected reasoning summary text, got %#v", v.Summary)
			}
		}
	}
	if !haveOutputMessage {
		t.Fatalf("expected an OutputMessage with output_text content")
	}
	if !haveReasoning {
		t.Fatalf("expected a Reasoning item with summary text")
	}
}

func TestResponsesStream_UsageWithCachedTokens(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created"}`,
		`data: {"type":"response.output_item.added","item":{"type":"message","role":"assistant"}}`,
		`data: {"type":"response.content_part.added","part":{"type":"text","text":"Hello"},"item_id":"msg_1","content_index":0}`,
		`data: {"type":"response.content_part.done","part":{"type":"text","text":"Hello"},"item_id":"msg_1","content_index":0}`,
		`data: {"type":"response.completed","response":{"usage":{"input_tokens":100,"output_tokens":50,"total_tokens":150,"input_tokens_details":{"cached_tokens":25},"output_tokens_details":{"reasoning_tokens":10}}}}`,
		"",
	}, "\n")

	stream := &ResponsesStream{ctx: context.Background(), model: "gpt-4o", stream: strings.NewReader(sse)}

	for yield := range stream.Iter() {
		_ = yield
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	usage := stream.Usage()
	if usage.InputTokens != 100 {
		t.Errorf("expected InputTokens=100, got %d", usage.InputTokens)
	}
	if usage.OutputTokens != 50 {
		t.Errorf("expected OutputTokens=50, got %d", usage.OutputTokens)
	}
	if usage.CachedInputTokens != 25 {
		t.Errorf("expected CachedInputTokens=25, got %d", usage.CachedInputTokens)
	}
}

func TestConvertMessageToInput_ForeignToolCallOmitsResponsesItemID(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Thought{Text: "Planning..."},
		},
		ToolCalls: []llms.ToolCall{
			{
				ID:        "toolu_01foreign",
				Name:      "run_shell_cmd",
				Arguments: json.RawMessage(`{"command":"ls"}`),
				Metadata:  map[string]string{"openai:item_type": "function"},
			},
		},
	}

	items, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(items) != 1 {
		t.Fatalf("expected one function call, got %d (%#v)", len(items), items)
	}
	fc, ok := items[0].(FunctionCall)
	if !ok {
		t.Fatalf("expected FunctionCall, got %T", items[0])
	}
	if fc.ID != "" {
		t.Fatalf("expected foreign tool call item ID to be omitted, got %q", fc.ID)
	}
	if fc.CallID != "toolu_01foreign" {
		t.Fatalf("expected original call ID to be preserved, got %q", fc.CallID)
	}
}

func TestConvertMessageToInput_NativeResponsesToolCallMissingItemIDReturnsError(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		ToolCalls: []llms.ToolCall{
			{
				ID:        "call_missing",
				Name:      "run_shell_cmd",
				Arguments: json.RawMessage(`{"command":"ls"}`),
				Metadata:  map[string]string{"openai:item_type": "function_call"},
			},
		},
	}

	_, err := convertMessageToInput(msg, inputConversion{})
	if err == nil {
		t.Fatal("expected native Responses tool call without an item ID to fail")
	}
	if !strings.Contains(err.Error(), "missing openai:item_id metadata") {
		t.Fatalf("expected missing openai:item_id metadata error, got %v", err)
	}
}

func TestConvertMessageToInput_ChatCompletionsCustomToolCallReturnsError(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		ToolCalls: []llms.ToolCall{
			{
				ID:        "call_custom",
				Name:      "code_exec",
				Arguments: json.RawMessage(`print("hello")`),
				Metadata:  map[string]string{"openai:item_type": "custom"},
			},
		},
	}

	if _, err := convertMessageToInput(msg, inputConversion{}); err == nil {
		t.Fatal("expected Chat Completions custom tool replay to fail")
	}
}

func TestConvertMessageToInput_ReasoningPairedWithToolCall(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Thought{ID: "rs_pair", Text: "Need to inspect files"},
		},
		ToolCalls: []llms.ToolCall{
			{
				ID:        "call1",
				Name:      "run_shell_cmd",
				Arguments: json.RawMessage(`{"command":"ls"}`),
				Metadata: map[string]string{
					"openai:item_id":   "fc_123",
					"openai:item_type": "function_call",
				},
			},
		},
	}
	items, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(items) != 2 {
		t.Fatalf("expected 2 items (reasoning + tool), got %d", len(items))
	}
	if _, ok := items[0].(Reasoning); !ok {
		t.Fatalf("expected first item to be Reasoning, got %T", items[0])
	}
	fc, ok := items[1].(FunctionCall)
	if !ok {
		t.Fatalf("expected second item to be FunctionCall, got %T", items[1])
	}
	if fc.ID != "fc_123" {
		t.Fatalf("expected FunctionCall ID 'fc_123', got %q", fc.ID)
	}
	if fc.CallID != "call1" {
		t.Fatalf("expected FunctionCall CallID 'call1', got %q", fc.CallID)
	}
}

func TestConvertMessageToInput_PreservesReasoningOrderAcrossToolCalls(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Thought{ID: "rs_tool", Text: "Need a tool call", Summary: true},
			&content.Text{Text: "Working..."},
		},
		ToolCalls: []llms.ToolCall{
			{
				ID:        "call1",
				Name:      "run_shell_cmd",
				Arguments: json.RawMessage(`{"command":"ls"}`),
				Metadata: map[string]string{
					"openai:item_id":   "fc_999",
					"openai:item_type": "function_call",
				},
			},
			{
				ID:        "call2",
				Name:      "run_shell_cmd",
				Arguments: json.RawMessage(`{"command":"pwd"}`),
				Metadata: map[string]string{
					"openai:item_id":   "fc_1000",
					"openai:item_type": "function_call",
				},
			},
		},
	}

	items, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(items) != 4 {
		t.Fatalf("expected 4 items, got %d (%#v)", len(items), items)
	}

	if r, ok := items[0].(Reasoning); !ok || r.ID != "rs_tool" {
		t.Fatalf("expected first item to be reasoning rs_tool, got %#v", items[0])
	}
	if _, ok := items[1].(OutputMessage); !ok {
		t.Fatalf("expected second item to be OutputMessage, got %T", items[1])
	}
	if fc, ok := items[2].(FunctionCall); !ok || fc.ID != "fc_999" {
		t.Fatalf("expected third item to be FunctionCall fc_999, got %#v", items[2])
	}
	if fc, ok := items[3].(FunctionCall); !ok || fc.ID != "fc_1000" {
		t.Fatalf("expected fourth item to be FunctionCall fc_1000, got %#v", items[3])
	}
}

func TestConvertMessageToInput_MultiMessageReasoningToolTextSequence(t *testing.T) {
	messages := []llms.Message{
		{
			Role: "assistant",
			Content: content.Content{
				&content.Thought{ID: "rs_tool", Text: "Need tool output", Summary: true},
				&content.Text{Text: "I'll run pwd and ls before summarizing."},
			},
			ToolCalls: []llms.ToolCall{
				{
					ID:        "tool_call_1",
					Name:      "run_shell_cmd",
					Arguments: json.RawMessage(`{"command":"ls"}`),
					Metadata: map[string]string{
						"openai:item_id":   "fc_111",
						"openai:item_type": "function_call",
					},
				},
			},
		},
		{
			Role:    "user",
			Content: content.FromText("Here are the tool results."),
		},
		{
			Role:       "tool",
			ToolCallID: "tool_call_1",
			Content:    content.FromText("file_a\nfile_b"),
		},
		{
			Role: "assistant",
			Content: content.Content{
				&content.Thought{ID: "rs_final", Text: "Summarize results", Summary: true},
				&content.Text{Text: "Listed files successfully."},
			},
		},
	}

	var sequence []ResponseInput
	for i, msg := range messages {
		items, err := convertMessageToInput(msg, inputConversion{})
		if err != nil {
			t.Fatalf("message %d conversion failed: %v", i+1, err)
		}
		sequence = append(sequence, items...)
	}

	if len(sequence) != 7 {
		t.Fatalf("expected 7 replay items, got %d (%#v)", len(sequence), sequence)
	}

	if r, ok := sequence[0].(Reasoning); !ok || r.ID != "rs_tool" {
		t.Fatalf("expected first item reasoning rs_tool, got %#v", sequence[0])
	}
	if _, ok := sequence[1].(OutputMessage); !ok {
		t.Fatalf("expected second item assistant OutputMessage announcing plan, got %#v", sequence[1])
	}
	if fc, ok := sequence[2].(FunctionCall); !ok || fc.ID != "fc_111" {
		t.Fatalf("expected third item function call fc_111, got %#v", sequence[2])
	}
	if inMsg, ok := sequence[3].(InputMessage); !ok || inMsg.Role != "user" {
		t.Fatalf("expected fourth item user InputMessage, got %#v", sequence[3])
	}
	if out, ok := sequence[4].(FunctionCallOutput); !ok || out.CallID != "tool_call_1" {
		t.Fatalf("expected fifth item FunctionCallOutput for tool_call_1, got %#v", sequence[4])
	}
	if r, ok := sequence[5].(Reasoning); !ok || r.ID != "rs_final" {
		t.Fatalf("expected sixth item reasoning rs_final, got %#v", sequence[5])
	}
	if outMsg, ok := sequence[6].(OutputMessage); !ok || len(outMsg.Content) == 0 {
		t.Fatalf("expected seventh item assistant OutputMessage, got %#v", sequence[6])
	}
}

// Test that the phase field is parsed from streaming events and stored in message metadata.
func TestResponsesStream_PhaseFieldParsed(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created","response":{"id":"resp_1"}}`,
		`data: {"type":"response.output_item.added","item":{"type":"message","id":"msg_1","role":"assistant","phase":"commentary"},"output_index":0}`,
		`data: {"type":"response.output_text.delta","delta":"I'll start by analyzing...","item_id":"msg_1","content_index":0}`,
		`data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}}`,
		"",
	}, "\n")

	stream := &ResponsesStream{ctx: context.Background(), model: "gpt-5.4", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	msg := stream.Message()
	if msg.Metadata == nil {
		t.Fatalf("expected message metadata to be non-nil")
	}
	if got := msg.Metadata["openai:phase"]; got != "commentary" {
		t.Fatalf("expected openai:phase='commentary', got %q", got)
	}
}

// Test that phase is preserved through the full round-trip: stream -> Message -> convertMessageToInput -> OutputMessage.
func TestConvertMessageToInput_PhasePreservedRoundTrip(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Text{Text: "Here's the refactored code..."},
		},
		Metadata: map[string]string{
			"openai:phase": "final_answer",
		},
	}

	inputs, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("convertMessageToInput returned error: %v", err)
	}
	if len(inputs) != 1 {
		t.Fatalf("expected 1 input, got %d", len(inputs))
	}

	outMsg, ok := inputs[0].(OutputMessage)
	if !ok {
		t.Fatalf("expected OutputMessage, got %T", inputs[0])
	}
	if outMsg.Phase != "final_answer" {
		t.Fatalf("expected Phase='final_answer', got %q", outMsg.Phase)
	}
}

// Test that phase is correctly set to "commentary" on replay.
func TestConvertMessageToInput_CommentaryPhase(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Text{Text: "I'll start by analyzing the auth module..."},
		},
		Metadata: map[string]string{
			"openai:phase": "commentary",
		},
	}

	inputs, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("convertMessageToInput returned error: %v", err)
	}
	if len(inputs) != 1 {
		t.Fatalf("expected 1 input, got %d", len(inputs))
	}

	outMsg, ok := inputs[0].(OutputMessage)
	if !ok {
		t.Fatalf("expected OutputMessage, got %T", inputs[0])
	}
	if outMsg.Phase != "commentary" {
		t.Fatalf("expected Phase='commentary', got %q", outMsg.Phase)
	}
}

// Test that messages without phase metadata produce OutputMessage with empty Phase (omitted in JSON).
func TestConvertMessageToInput_NoPhaseOmitted(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Text{Text: "Hello!"},
		},
	}

	inputs, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("convertMessageToInput returned error: %v", err)
	}
	if len(inputs) != 1 {
		t.Fatalf("expected 1 input, got %d", len(inputs))
	}

	outMsg, ok := inputs[0].(OutputMessage)
	if !ok {
		t.Fatalf("expected OutputMessage, got %T", inputs[0])
	}
	if outMsg.Phase != "" {
		t.Fatalf("expected empty Phase for message without metadata, got %q", outMsg.Phase)
	}

	// Verify it's omitted from JSON
	data, err := json.Marshal(outMsg)
	if err != nil {
		t.Fatalf("json.Marshal error: %v", err)
	}
	if strings.Contains(string(data), "phase") {
		t.Fatalf("expected 'phase' to be omitted from JSON when empty, got %s", data)
	}
}

// Test that phase is preserved alongside reasoning and tool calls in a complex multi-item sequence.
func TestConvertMessageToInput_PhaseWithReasoningAndToolCalls(t *testing.T) {
	msg := llms.Message{
		Role: "assistant",
		Content: content.Content{
			&content.Thought{ID: "rs_1", Text: "Planning...", Summary: true},
			&content.Text{Text: "I'll run this command."},
		},
		ToolCalls: []llms.ToolCall{
			{
				ID:        "call_1",
				Name:      "run_cmd",
				Arguments: json.RawMessage(`{"cmd":"ls"}`),
				Metadata: map[string]string{
					"openai:item_id":   "fc_1",
					"openai:item_type": "function_call",
				},
			},
		},
		Metadata: map[string]string{
			"openai:phase": "commentary",
		},
	}

	inputs, err := convertMessageToInput(msg, inputConversion{})
	if err != nil {
		t.Fatalf("convertMessageToInput returned error: %v", err)
	}

	// Should be: Reasoning, OutputMessage (with phase), FunctionCall
	if len(inputs) != 3 {
		t.Fatalf("expected 3 inputs, got %d (%#v)", len(inputs), inputs)
	}

	if _, ok := inputs[0].(Reasoning); !ok {
		t.Fatalf("expected first item to be Reasoning, got %T", inputs[0])
	}
	outMsg, ok := inputs[1].(OutputMessage)
	if !ok {
		t.Fatalf("expected second item to be OutputMessage, got %T", inputs[1])
	}
	if outMsg.Phase != "commentary" {
		t.Fatalf("expected OutputMessage Phase='commentary', got %q", outMsg.Phase)
	}
	if _, ok := inputs[2].(FunctionCall); !ok {
		t.Fatalf("expected third item to be FunctionCall, got %T", inputs[2])
	}
}

// A document goes in an "input_file" item: its bytes as a data URI in
// file_data, or a URL in file_url. An input_image with a PDF in it is refused.
// OpenAI reads the file's type from its name, so a document that names none
// is named for its type: the declared one over a guess from the URL's path.
func TestConvertContentToInputContent_EncodesDocuments(t *testing.T) {
	inputs, err := inputConversion{}.inputContent(content.Content{
		&content.DocumentURL{URL: "data:application/pdf;base64,JVBERi0=", Filename: "menu.pdf"},
		&content.DocumentURL{URL: "https://example.com/files/report.pdf"},
		&content.DocumentURL{URL: "https://cdn.example.com/blobs/8f3a.bin", MimeType: "application/pdf"},
		&content.DocumentURL{URL: "https://cdn.example.com/blobs/8f3a"},
	})
	require.NoError(t, err)
	encoded, err := json.Marshal(inputs)
	require.NoError(t, err)
	assert.JSONEq(t, `[
		{"type":"input_file","filename":"menu.pdf","file_data":"data:application/pdf;base64,JVBERi0="},
		{"type":"input_file","filename":"document.pdf","file_url":"https://example.com/files/report.pdf"},
		{"type":"input_file","filename":"document.pdf","file_url":"https://cdn.example.com/blobs/8f3a.bin"},
		{"type":"input_file","filename":"document","file_url":"https://cdn.example.com/blobs/8f3a"}
	]`, string(encoded))
}

func TestResponsesGenerate_UnsupportedVideoReturnsStreamError(t *testing.T) {
	api := NewResponsesAPI("key", "gpt-5")

	stream := api.Generate(context.Background(), nil, []llms.Message{{
		Role: "user",
		Content: content.Content{
			&content.VideoURL{URL: "https://example.com/clip.mp4", MimeType: "video/mp4"},
		},
	}}, nil, nil)

	require.Error(t, stream.Err())
	assert.Contains(t, stream.Err().Error(), "openai responses: unsupported content item type *content.VideoURL")
}

func TestConvertMessageToInput_ToolErrorResult(t *testing.T) {
	items, err := convertMessageToInput(llms.Message{
		Role:       "tool",
		ToolCallID: "tool_call_err",
		Content:    content.FromText("connection refused"),
		IsError:    true,
	}, inputConversion{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(items) != 1 {
		t.Fatalf("expected 1 item, got %d (%#v)", len(items), items)
	}
	out, ok := items[0].(FunctionCallOutput)
	if !ok || out.CallID != "tool_call_err" {
		t.Fatalf("expected FunctionCallOutput for tool_call_err, got %#v", items[0])
	}
	if out.Output != `{"error":"connection refused"}` {
		t.Fatalf("expected text error to be wrapped in error JSON, got %q", out.Output)
	}

	items, err = convertMessageToInput(llms.Message{
		Role:       "tool",
		ToolCallID: "tool_call_err2",
		Content:    content.FromRawJSON(json.RawMessage(`{"error": "connection refused"}`)),
		IsError:    true,
	}, inputConversion{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(items) != 1 {
		t.Fatalf("expected 1 item, got %d (%#v)", len(items), items)
	}
	out, ok = items[0].(FunctionCallOutput)
	if !ok {
		t.Fatalf("expected FunctionCallOutput, got %#v", items[0])
	}
	if out.Output != `{"error": "connection refused"}` {
		t.Fatalf("expected JSON error payload to pass through unchanged, got %q", out.Output)
	}
}

// The reasoning item's encrypted content reaches consumers that keep thoughts
// from the stream, not only Message(): the item's last streamed piece carries
// the content and its provenance before the thought is done.
func TestResponsesAPI_ReasoningStreamsEncryptedContentWithProvenance(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created","response":{"id":"resp_1"}}`,
		`data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1","summary":[]},"output_index":0}`,
		`data: {"type":"response.reasoning_summary_text.delta","delta":"Comparing.","item_id":"rs_1"}`,
		`data: {"type":"response.reasoning_summary_text.done","text":"Comparing.","item_id":"rs_1"}`,
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"gAAAAenc","summary":[{"type":"summary_text","text":"Comparing."}]},"output_index":0}`,
		`data: {"type":"response.completed"}`,
		"",
	}, "\n")
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sse))
	}))
	defer ts.Close()

	stream := NewResponsesAPI("", "gpt-5").WithEndpoint(ts.URL, "Test").
		Generate(context.Background(), content.FromText("sys"), []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
	var statuses []llms.StreamStatus
	var thoughts []content.Thought
	for status := range stream.Iter() {
		statuses = append(statuses, status)
		if status == llms.StreamStatusThinking {
			thoughts = append(thoughts, stream.Thought())
		}
	}
	require.NoError(t, stream.Err())

	assert.Equal(t, []llms.StreamStatus{
		llms.StreamStatusThinking, llms.StreamStatusThinking, llms.StreamStatusThinkingDone,
		llms.StreamStatusThinking, llms.StreamStatusThinkingDone,
	}, statuses)
	provenance := map[string]string{
		"openai:reasoning_format":   "openai-responses-v1",
		"openai:reasoning_endpoint": strings.TrimPrefix(ts.URL, "http://"),
	}
	assert.Equal(t, content.Thought{ID: "rs_1", Encrypted: "gAAAAenc", Metadata: provenance, Summary: true}, thoughts[len(thoughts)-1])
	require.Len(t, stream.Message().Content, 1)
	assert.Equal(t, &content.Thought{ID: "rs_1", Text: "Comparing.", Encrypted: "gAAAAenc", Metadata: provenance, Summary: true}, stream.Message().Content[0])
}

// Encrypted content replays, next to the ID, only to the endpoint that
// produced it; every other thought with an ID replays by ID alone.
func TestConvertMessageToInput_ReasoningReplaysEncryptedContentToItsEndpoint(t *testing.T) {
	fromOpenAI := map[string]string{"openai:reasoning_format": "openai-responses-v1", "openai:reasoning_endpoint": "api.openai.com"}
	thought := func(id, encrypted string, metadata map[string]string) *content.Thought {
		return &content.Thought{ID: id, Text: "Comparing.", Encrypted: encrypted, Metadata: metadata, Summary: true}
	}
	tests := []struct {
		name     string
		thought  *content.Thought
		endpoint string
		want     string
	}{
		{
			name:     "same endpoint",
			thought:  thought("rs_1", "gAAAAenc", fromOpenAI),
			endpoint: "https://api.openai.com/v1/responses",
			want:     `{"type":"reasoning","id":"rs_1","encrypted_content":"gAAAAenc","summary":[{"type":"summary_text","text":"Comparing."}]}`,
		},
		{
			name:     "same endpoint over WebSocket",
			thought:  thought("rs_1", "gAAAAenc", fromOpenAI),
			endpoint: "wss://api.openai.com/v1/responses",
			want:     `{"type":"reasoning","id":"rs_1","encrypted_content":"gAAAAenc","summary":[{"type":"summary_text","text":"Comparing."}]}`,
		},
		{
			// xAI's reasoning IDs also start with rs_, so only the
			// provenance tells the content apart.
			name:     "OpenAI content to xAI",
			thought:  thought("rs_1", "gAAAAenc", fromOpenAI),
			endpoint: "https://api.x.ai/v1/responses",
			want:     `{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Comparing."}]}`,
		},
		{
			name:     "content without provenance",
			thought:  thought("rs_1", "gAAAAenc", nil),
			endpoint: "https://api.openai.com/v1/responses",
			want:     `{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Comparing."}]}`,
		},
		{
			name:     "recorded before content was requested",
			thought:  thought("rs_legacy", "", nil),
			endpoint: "https://api.openai.com/v1/responses",
			want:     `{"type":"reasoning","id":"rs_legacy","summary":[{"type":"summary_text","text":"Comparing."}]}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			msg := llms.Message{Role: "assistant", Content: content.Content{tt.thought}}
			items, err := convertMessageToInput(msg, newInputConversion([]llms.Message{msg}, tt.endpoint))
			require.NoError(t, err)
			raw, err := json.Marshal(items)
			require.NoError(t, err)
			assert.JSONEq(t, `[`+tt.want+`]`, string(raw))
		})
	}
}

// Anthropic's redacted thinking carries content but no ID and is not
// replayed to the Responses API.
func TestConvertMessageToInput_SkipsThoughtWithoutID(t *testing.T) {
	items, err := convertMessageToInput(llms.Message{Role: "assistant", Content: content.Content{
		&content.Thought{Text: "(Redacted)", Encrypted: "anthropic-blob", Summary: true},
	}}, newInputConversion(nil, "https://api.openai.com/v1/responses"))
	require.NoError(t, err)
	assert.Empty(t, items)
}

func TestResponsesAPI_RequestsReasoningEncryptedContent(t *testing.T) {
	var body map[string]any
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"response.completed\"}\n\n"))
	}))
	defer ts.Close()

	stream := NewResponsesAPI("", "gpt-5").WithEndpoint(ts.URL, "Test").
		Generate(context.Background(), content.FromText("sys"), []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())
	assert.Equal(t, []any{"reasoning.encrypted_content"}, body["include"])
}

// A Responses thought continued on Chat Completions (OpenRouter) carries its
// format, which lets OpenRouter drop the content for an upstream that cannot
// read it instead of failing the request.
func TestChatCompletions_ReplaysResponsesReasoningFormat(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"type":"response.created"}`,
		`data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1","summary":[]},"output_index":0}`,
		`data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"gAAAAenc","summary":[]},"output_index":0}`,
		`data: {"type":"response.completed"}`,
		"",
	}, "\n")
	stream := &ResponsesStream{ctx: context.Background(), model: "gpt-5", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	payload, err := NewChatCompletionsAPI("", "anthropic/claude-sonnet-4.5").
		WithAssistantReasoningReplay().
		BuildPayload(nil, []llms.Message{stream.Message()}, nil, nil)
	require.NoError(t, err)
	messages := payload["messages"].([]Message)
	require.Len(t, messages, 1)
	require.Len(t, messages[0].ReasoningDetails, 1)
	detail := messages[0].ReasoningDetails[0]
	assert.Equal(t, "reasoning.encrypted", detail.Type)
	assert.Equal(t, "gAAAAenc", detail.Data)
	assert.Equal(t, "openai-responses-v1", detail.Format)
}

// Test helpers used by single-message unit tests in this package.
func newInputConversion(messages []llms.Message, endpoint string) inputConversion {
	cfg := newResponsesConfig("gpt-5")
	return cfg.newInputConversion(messages, endpoint)
}

func convertMessageToInput(msg llms.Message, conversion inputConversion) ([]ResponseInput, error) {
	return conversion.convertMessages([]llms.Message{msg})
}

func captureWSRequestServer(t *testing.T, onRequest func(body map[string]any)) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Logf("websocket accept error: %v", err)
			return
		}
		defer conn.CloseNow()

		_, raw, err := conn.Read(r.Context())
		if err != nil {
			t.Logf("websocket read error: %v", err)
			return
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Logf("websocket json error: %v", err)
			return
		}
		onRequest(body)

		for _, ev := range []string{
			`{"type":"response.created","response":{"id":"resp_ws_1"}}`,
			`{"type":"response.completed","response":{"id":"resp_ws_1"}}`,
		} {
			if err := conn.Write(r.Context(), websocket.MessageText, []byte(ev)); err != nil {
				return
			}
		}
	}))
}

func TestResponsesAPI_EncryptedReasoningOnly(t *testing.T) {
	const vertexEndpoint = "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/meta/v1/responses"
	sameOrigin := map[string]string{
		reasoningFormatKey:   responsesReasoningFormat,
		reasoningEndpointKey: "aiplatform.googleapis.com",
	}
	wrongFormatSameHost := map[string]string{
		reasoningFormatKey:   "anthropic-claude-v1",
		reasoningEndpointKey: "aiplatform.googleapis.com",
	}
	otherOrigin := map[string]string{
		reasoningFormatKey:   responsesReasoningFormat,
		reasoningEndpointKey: "api.openai.com",
	}

	t.Run("same-endpoint encrypted reasoning survives with sibling item IDs intact", func(t *testing.T) {
		msgs := []llms.Message{
			{
				Role: "assistant",
				ID:   "msg_same",
				Content: content.Content{
					&content.Thought{ID: "rs_same", Encrypted: "enc-vtx", Metadata: sameOrigin},
					&content.Text{Text: "calling tool"},
				},
				ToolCalls: []llms.ToolCall{
					{
						ID:        "call_1",
						Name:      "read",
						Arguments: json.RawMessage(`{}`),
						Metadata:  map[string]string{"openai:item_type": "function_call", "openai:item_id": "fc_same"},
					},
				},
			},
		}
		api := NewResponsesAPI("", "muse-ember-1.0").WithEndpoint(vertexEndpoint, "Vertex").WithStore(false).WithEncryptedReasoningOnly()
		items, err := api.newInputConversion(msgs, api.endpoint).convertMessages(msgs)
		require.NoError(t, err)
		require.Len(t, items, 3)

		reasoning, ok := items[0].(Reasoning)
		require.True(t, ok)
		assert.Equal(t, "rs_same", reasoning.ID)
		assert.Equal(t, "enc-vtx", reasoning.EncryptedContent)

		outMsg, ok := items[1].(OutputMessage)
		require.True(t, ok)
		assert.Equal(t, "msg_same", outMsg.ID)

		fc, ok := items[2].(FunctionCall)
		require.True(t, ok)
		assert.Equal(t, "fc_same", fc.ID)
		assert.Equal(t, "call_1", fc.CallID)
	})

	t.Run("dropped reasoning clears sibling msg/fc/custom IDs and skips bare image_generation_call regardless of content order", func(t *testing.T) {
		msgs := []llms.Message{
			{
				Role: "assistant",
				ID:   "msg_foreign",
				Content: content.Content{
					// Text appears BEFORE the dropped thought to verify pre-scan clears OutputMessage.ID too.
					&content.Text{Text: "before thought"},
					&content.ImageURL{URL: "https://example.com/img.png", Metadata: map[string]string{"openai:item_id": "ig_123"}},
					&content.Thought{ID: "rs_from_openai", Encrypted: "enc-oai", Metadata: otherOrigin},
					&content.Thought{ID: "rs_wrong_format", Encrypted: "enc-anth", Metadata: wrongFormatSameHost},
					&content.Thought{ID: "rs_bare"},
				},
				ToolCalls: []llms.ToolCall{
					{
						ID:        "call_fn",
						Name:      "read",
						Arguments: json.RawMessage(`{}`),
						Metadata:  map[string]string{"openai:item_type": "function_call", "openai:item_id": "fc_foreign"},
					},
					{
						ID:        "call_custom",
						Name:      "patch",
						Arguments: json.RawMessage(`"diff"`),
						Metadata:  map[string]string{"openai:item_type": "custom_tool_call", "openai:item_id": "ctc_foreign"},
					},
				},
			},
		}
		api := NewResponsesAPI("", "muse-ember-1.0").WithEndpoint(vertexEndpoint, "Vertex").WithStore(false).WithEncryptedReasoningOnly()
		items, err := api.newInputConversion(msgs, api.endpoint).convertMessages(msgs)
		require.NoError(t, err)
		require.Len(t, items, 3)

		outMsg, ok := items[0].(OutputMessage)
		require.True(t, ok)
		assert.Empty(t, outMsg.ID, "OutputMessage.ID must be cleared when paired reasoning is omitted")

		fc, ok := items[1].(FunctionCall)
		require.True(t, ok)
		assert.Empty(t, fc.ID, "FunctionCall.ID must be cleared when paired reasoning is omitted")
		assert.Equal(t, "call_fn", fc.CallID)

		ctc, ok := items[2].(CustomToolCall)
		require.True(t, ok)
		assert.Empty(t, ctc.ID, "CustomToolCall.ID must be cleared when paired reasoning is omitted")
		assert.Equal(t, "call_custom", ctc.CallID)
	})

	t.Run("WithStore(false) alone still preserves ID-only reasoning replay for OpenAI compatibility", func(t *testing.T) {
		msgs := []llms.Message{
			{
				Role: "assistant",
				ID:   "msg_legacy",
				Content: content.Content{
					&content.Thought{ID: "rs_legacy", Text: "thinking", Summary: true},
					&content.Text{Text: "done"},
				},
			},
		}
		api := NewResponsesAPI("", "gpt-5.4-mini").WithStore(false)
		items, err := api.newInputConversion(msgs, api.endpoint).convertMessages(msgs)
		require.NoError(t, err)
		require.Len(t, items, 2)
		reasoning, ok := items[0].(Reasoning)
		require.True(t, ok)
		assert.Equal(t, "rs_legacy", reasoning.ID)
		assert.Empty(t, reasoning.EncryptedContent)
		outMsg, ok := items[1].(OutputMessage)
		require.True(t, ok)
		assert.Equal(t, "msg_legacy", outMsg.ID)
	})

	t.Run("end-to-end SSE and WebSocket Generate with WithEncryptedReasoningOnly", func(t *testing.T) {
		makeMessages := func(endpoint string) []llms.Message {
			localOrigin := map[string]string{
				reasoningFormatKey:   responsesReasoningFormat,
				reasoningEndpointKey: reasoningEndpoint(endpoint),
			}
			return []llms.Message{
				{Role: "user", Content: content.FromText("hi")},
				{
					Role: "assistant",
					ID:   "msg_turn1",
					Content: content.Content{
						&content.Thought{ID: "rs_foreign", Encrypted: "enc-oai", Metadata: otherOrigin},
						&content.Thought{ID: "rs_local_bare", Metadata: localOrigin},
						&content.Thought{ID: "rs_local_enc", Encrypted: "enc-local", Metadata: localOrigin},
						&content.Text{Text: "hello"},
					},
				},
			}
		}

		// SSE end-to-end
		var sseBody map[string]any
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			require.NoError(t, json.NewDecoder(r.Body).Decode(&sseBody))
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"type\":\"response.completed\"}\n\n"))
		}))
		defer ts.Close()

		stream := NewResponsesAPI("", "muse-ember-1.0").
			WithEndpoint(ts.URL, "Vertex").
			WithStore(false).
			WithEncryptedReasoningOnly().
			WithThinking(EffortMax).
			Generate(context.Background(), content.FromText("sys"), makeMessages(ts.URL), nil, nil)
		for range stream.Iter() {
		}
		require.NoError(t, stream.Err())
		assert.Equal(t, false, sseBody["store"])
		assert.Equal(t, "max", sseBody["reasoning"].(map[string]any)["effort"])
		sseInput := sseBody["input"].([]any)
		require.Len(t, sseInput, 3)
		assert.Equal(t, "reasoning", sseInput[1].(map[string]any)["type"])
		assert.Equal(t, "rs_local_enc", sseInput[1].(map[string]any)["id"])
		assert.Equal(t, "enc-local", sseInput[1].(map[string]any)["encrypted_content"])
		assert.NotContains(t, sseInput[2].(map[string]any), "id", "msg_turn1 cleared because rs_foreign/rs_local_bare were omitted")

		// WebSocket end-to-end through real ws.Generate
		var wsBody map[string]any
		wsServer := captureWSRequestServer(t, func(body map[string]any) { wsBody = body })
		defer wsServer.Close()

		ws := NewWebSocketResponsesAPI("", "muse-ember-1.0").
			WithEndpoint(wsEndpoint(wsServer), "Vertex").
			WithStore(false).
			WithEncryptedReasoningOnly().
			WithThinking(EffortMax)
		defer ws.Close()

		wsStream := ws.Generate(context.Background(), content.FromText("sys"), makeMessages(wsEndpoint(wsServer)), nil, nil)
		for range wsStream.Iter() {
		}
		require.NoError(t, wsStream.Err())
		assert.Equal(t, false, wsBody["store"])
		assert.Equal(t, "max", wsBody["reasoning"].(map[string]any)["effort"])
		wsInput := wsBody["input"].([]any)
		require.Len(t, wsInput, 3)
		assert.Equal(t, "reasoning", wsInput[1].(map[string]any)["type"])
		assert.Equal(t, "rs_local_enc", wsInput[1].(map[string]any)["id"])
		assert.NotContains(t, wsInput[2].(map[string]any), "id")
	})

	t.Run("system prompt conversion error is not double-wrapped", func(t *testing.T) {
		stream := NewResponsesAPI("", "gpt-5").
			Generate(context.Background(), content.Content{&content.VideoURL{URL: "https://example.com/v.mp4"}}, []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
		for range stream.Iter() {
		}
		require.Error(t, stream.Err())
		assert.Contains(t, stream.Err().Error(), "responses: failed to convert system message:")
		assert.NotContains(t, stream.Err().Error(), "failed to convert message role=system")
	})
}
