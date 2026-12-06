package anthropic

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/oauth2"
)

// Helper to create SSE data lines
func sseEvent(data any) string {
	jsonData, err := json.Marshal(data)
	if err != nil {
		panic(fmt.Sprintf("Failed to marshal SSE event data: %v", err))
	}
	// Anthropic uses event: event_type\ndata: json_payload\n\n format
	// We just need the data: part for the scanner used in Iter
	return fmt.Sprintf("data: %s\n\n", string(jsonData))
}

// Helper to create a NopCloser for testing streams
type stringNopCloser struct {
	io.Reader
}

func (s *stringNopCloser) Close() error { return nil }

func newTestStream(content string) io.ReadCloser {
	return &stringNopCloser{strings.NewReader(content)}
}

// newTestAnthropicStream is a helper for creating Anthropic streams for testing,
// ensuring required fields like context are initialized.
func newTestAnthropicStream(ctx context.Context, model, content string) *Stream {
	if ctx == nil {
		ctx = context.Background() // Default to background context if nil
	}
	return &Stream{
		ctx:    ctx, // Initialize context
		model:  model,
		stream: newTestStream(content),
	}
}

func numPtr(i int) *int {
	return &i
}

func TestAnthropicStreamHandling(t *testing.T) {
	t.Run("Zero Argument Tool Call", func(t *testing.T) {
		var streamContent strings.Builder

		// Simulate Anthropic SSE stream for a zero-arg tool call
		streamContent.WriteString(sseEvent(streamEvent{
			Type: "message_start",
			Message: &messageEvent{
				Role:  "assistant",
				Usage: &usage{CacheReadInputTokens: numPtr(10), InputTokens: numPtr(10), OutputTokens: numPtr(1)},
			},
		}))
		streamContent.WriteString(sseEvent(streamEvent{
			Type:  "content_block_start",
			Index: 0,
			ContentBlock: &contentBlock{
				Type:  "tool_use",
				ID:    "toolu_01",
				Name:  "getDiagnostics",
				Input: json.RawMessage(`{}`), // Key: Anthropic sends {} for zero args
			},
		}))
		streamContent.WriteString(sseEvent(streamEvent{
			Type:  "content_block_stop",
			Index: 0,
		}))
		streamContent.WriteString(sseEvent(streamEvent{
			Type: "message_delta",
			Delta: delta{
				StopReason: "tool_use",
			},
			Usage: &usage{OutputTokens: numPtr(5)}, // Simulate usage reporting
		}))
		streamContent.WriteString(sseEvent(streamEvent{
			Type: "message_stop",
		}))

		stream := newTestAnthropicStream(context.Background(), "claude-3-haiku", streamContent.String())
		var yieldedStatuses []llms.StreamStatus
		var toolCallAtBegin llms.ToolCall
		var toolCallAtReady llms.ToolCall

		iter := stream.Iter()
		iter(func(status llms.StreamStatus) bool {
			yieldedStatuses = append(yieldedStatuses, status)
			// Capture tool call state at relevant points
			if status == llms.StreamStatusToolCallBegin {
				toolCallAtBegin = stream.ToolCall()
			}
			if status == llms.StreamStatusToolCallReady {
				toolCallAtReady = stream.ToolCall()
			}
			return true
		})

		require.NoError(t, stream.Err(), "Stream iteration should succeed")

		// Assertions
		expectedStatuses := []llms.StreamStatus{
			llms.StreamStatusToolCallBegin,
			llms.StreamStatusToolCallReady,
		}
		assert.Equal(t, expectedStatuses, yieldedStatuses, "Expected stream statuses sequence")

		require.NotNil(t, stream.Message(), "Final message should not be nil")
		msg := stream.Message()
		assert.Equal(t, "assistant", msg.Role, "Message role should be assistant")
		require.Len(t, msg.ToolCalls, 1, "Should have one tool call")

		finalToolCall := msg.ToolCalls[0]
		assert.Equal(t, "toolu_01", finalToolCall.ID, "Tool call ID mismatch")
		assert.Equal(t, "getDiagnostics", finalToolCall.Name, "Tool call name mismatch")
		assert.JSONEq(t, `{}`, string(finalToolCall.Arguments), "Final tool call arguments should be '{}'")

		// Also check the ToolCall state captured during iteration
		assert.Equal(t, "toolu_01", toolCallAtBegin.ID, "Begin tool call ID mismatch")
		assert.JSONEq(t, `{}`, string(toolCallAtBegin.Arguments), "Begin tool call arguments should be '{}'")

		assert.Equal(t, "toolu_01", toolCallAtReady.ID, "Ready tool call ID mismatch")
		assert.JSONEq(t, `{}`, string(toolCallAtReady.Arguments), "Ready tool call arguments should be '{}'")

		usage := stream.Usage()
		assert.Equal(t, 10, usage.CachedInputTokens, "Cached input tokens mismatch")
		assert.Equal(t, 10, usage.InputTokens, "Input tokens mismatch")
		// Note: Output tokens are cumulative: 1 (start) -> 5 (end) = 5
		assert.Equal(t, 5, usage.OutputTokens, "Output tokens mismatch")
	})

	t.Run("Simple Argument Tool Call (Single Delta)", func(t *testing.T) {
		var streamContent strings.Builder
		toolArgsJSON := `{"query": "search terms"}`

		streamContent.WriteString(sseEvent(streamEvent{Type: "message_start", Message: &messageEvent{Role: "assistant"}}))
		streamContent.WriteString(sseEvent(streamEvent{
			Type:  "content_block_start",
			Index: 0,
			ContentBlock: &contentBlock{
				Type:  "tool_use",
				ID:    "toolu_02",
				Name:  "searchTool",
				Input: json.RawMessage(`{}`), // Starts with empty object
			},
		}))
		// Simulate arguments arriving in the *first* delta
		streamContent.WriteString(sseEvent(streamEvent{
			Type:  "content_block_delta",
			Index: 0,
			Delta: delta{
				Type:        "input_json_delta",
				PartialJSON: toolArgsJSON,
			},
		}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_stop", Index: 0}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_delta", Delta: delta{StopReason: "tool_use"}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_stop"}))

		stream := newTestAnthropicStream(context.Background(), "claude-3-haiku", streamContent.String())
		var yieldedStatuses []llms.StreamStatus
		var argsAtData string
		var argsAtReady string

		iter := stream.Iter()
		iter(func(status llms.StreamStatus) bool {
			yieldedStatuses = append(yieldedStatuses, status)
			// Capture arguments state specifically after the data delta and at ready
			if status == llms.StreamStatusToolCallDelta {
				argsAtData = string(stream.ToolCall().Arguments)
			}
			if status == llms.StreamStatusToolCallReady {
				argsAtReady = string(stream.ToolCall().Arguments)
			}
			return true
		})

		require.NoError(t, stream.Err(), "Stream iteration should succeed")

		expectedStatuses := []llms.StreamStatus{
			llms.StreamStatusToolCallBegin,
			llms.StreamStatusToolCallDelta, // Expect data status
			llms.StreamStatusToolCallReady,
		}
		assert.Equal(t, expectedStatuses, yieldedStatuses, "Expected stream statuses sequence")

		// Check intermediate state captured during iteration
		assert.JSONEq(t, toolArgsJSON, argsAtData, "Arguments after delta should match")
		assert.JSONEq(t, toolArgsJSON, argsAtReady, "Arguments at ready should match")

		// Check final state
		require.NotNil(t, stream.Message(), "Final message should not be nil")
		require.Len(t, stream.Message().ToolCalls, 1, "Should have one tool call")
		finalToolCall := stream.Message().ToolCalls[0]
		assert.Equal(t, "toolu_02", finalToolCall.ID, "Tool call ID mismatch")
		assert.Equal(t, "searchTool", finalToolCall.Name, "Tool call name mismatch")
		assert.JSONEq(t, toolArgsJSON, string(finalToolCall.Arguments), "Final tool call arguments should match")
	})

	t.Run("Complex Argument Tool Call (Multi Delta)", func(t *testing.T) {
		var streamContent strings.Builder
		delta1 := `{"query": "search terms", "filter":`
		delta2 := `{"type": "recent", "count":`
		delta3 := ` 10}}`
		finalArgsJSON := delta1 + delta2 + delta3 // `{"query": "search terms", "filter":{"type": "recent", "count": 10}}`

		streamContent.WriteString(sseEvent(streamEvent{Type: "message_start", Message: &messageEvent{Role: "assistant"}}))
		streamContent.WriteString(sseEvent(streamEvent{
			Type:  "content_block_start",
			Index: 0,
			ContentBlock: &contentBlock{
				Type:  "tool_use",
				ID:    "toolu_03",
				Name:  "complexSearch",
				Input: json.RawMessage(`{}`), // Starts empty
			},
		}))
		// Simulate arguments arriving over multiple deltas
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_delta", Index: 0, Delta: delta{Type: "input_json_delta", PartialJSON: delta1}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_delta", Index: 0, Delta: delta{Type: "input_json_delta", PartialJSON: delta2}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_delta", Index: 0, Delta: delta{Type: "input_json_delta", PartialJSON: delta3}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_stop", Index: 0}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_delta", Delta: delta{StopReason: "tool_use"}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_stop"}))

		stream := newTestAnthropicStream(context.Background(), "claude-3-haiku", streamContent.String())
		var yieldedStatuses []llms.StreamStatus
		var argsAfterDelta1 string
		var argsAfterDelta2 string
		var argsAfterDelta3 string
		var argsAtReady string

		callCount := 0
		iter := stream.Iter()
		iter(func(status llms.StreamStatus) bool {
			yieldedStatuses = append(yieldedStatuses, status)
			if status == llms.StreamStatusToolCallDelta {
				callCount++
				currentArgs := string(stream.ToolCall().Arguments)
				switch callCount {
				case 1:
					argsAfterDelta1 = currentArgs
				case 2:
					argsAfterDelta2 = currentArgs
				case 3:
					argsAfterDelta3 = currentArgs
				}
			}
			if status == llms.StreamStatusToolCallReady {
				argsAtReady = string(stream.ToolCall().Arguments)
			}
			return true
		})

		require.NoError(t, stream.Err(), "Stream iteration should succeed")

		expectedStatuses := []llms.StreamStatus{
			llms.StreamStatusToolCallBegin,
			llms.StreamStatusToolCallDelta,
			llms.StreamStatusToolCallDelta,
			llms.StreamStatusToolCallDelta,
			llms.StreamStatusToolCallReady,
		}
		assert.Equal(t, expectedStatuses, yieldedStatuses, "Expected stream statuses sequence")

		// Check intermediate states
		assert.Equal(t, delta1, argsAfterDelta1, "Args after delta 1 mismatch (replacement)")
		assert.Equal(t, delta1+delta2, argsAfterDelta2, "Args after delta 2 mismatch (append)")

		// Final checks use assert.JSONEq as they should be complete JSON
		assert.JSONEq(t, finalArgsJSON, argsAfterDelta3, "Args after delta 3 mismatch (final append)")
		assert.JSONEq(t, finalArgsJSON, argsAtReady, "Args at ready mismatch")

		// Check final message state
		require.NotNil(t, stream.Message(), "Final message should not be nil")
		require.Len(t, stream.Message().ToolCalls, 1, "Should have one tool call")
		finalToolCall := stream.Message().ToolCalls[0]
		assert.Equal(t, "toolu_03", finalToolCall.ID)
		assert.Equal(t, "complexSearch", finalToolCall.Name)
		assert.JSONEq(t, finalArgsJSON, string(finalToolCall.Arguments), "Final tool call arguments mismatch")
	})

	t.Run("Text Followed by Zero Argument Tool Call", func(t *testing.T) {
		var streamContent strings.Builder

		streamContent.WriteString(sseEvent(streamEvent{Type: "message_start", Message: &messageEvent{Role: "assistant"}}))
		// Text block
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_start", Index: 0, ContentBlock: &contentBlock{Type: "text"}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_delta", Index: 0, Delta: delta{Type: "text_delta", Text: "Okay, I "}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_delta", Index: 0, Delta: delta{Type: "text_delta", Text: "can do that."}})) // Split text
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_stop", Index: 0}))
		// Tool block
		streamContent.WriteString(sseEvent(streamEvent{
			Type:  "content_block_start",
			Index: 1, // Next block index
			ContentBlock: &contentBlock{
				Type:  "tool_use",
				ID:    "toolu_04", // New ID
				Name:  "getDiagnostics",
				Input: json.RawMessage(`{}`),
			},
		}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_stop", Index: 1}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_delta", Delta: delta{StopReason: "tool_use"}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_stop"}))

		stream := newTestAnthropicStream(context.Background(), "claude-3-haiku", streamContent.String())
		var yieldedStatuses []llms.StreamStatus
		var capturedTextParts []string
		var finalToolCall llms.ToolCall

		iter := stream.Iter()
		iter(func(status llms.StreamStatus) bool {
			yieldedStatuses = append(yieldedStatuses, status)
			if status == llms.StreamStatusText {
				capturedTextParts = append(capturedTextParts, stream.Text()) // Capture each text part
			}
			if status == llms.StreamStatusToolCallReady {
				finalToolCall = stream.ToolCall() // Capture final tool call state
			}
			return true
		})

		require.NoError(t, stream.Err(), "Stream iteration should succeed")

		expectedStatuses := []llms.StreamStatus{
			llms.StreamStatusText, // "Okay, I "
			llms.StreamStatusText, // "can do that."
			llms.StreamStatusToolCallBegin,
			llms.StreamStatusToolCallReady,
		}
		assert.Equal(t, expectedStatuses, yieldedStatuses, "Expected stream statuses sequence")

		// Check final message content
		require.NotNil(t, stream.Message(), "Final message should not be nil")
		msg := stream.Message()
		assert.Equal(t, "assistant", msg.Role, "Message role should be assistant")

		// Check accumulated text content part
		// Note: Content.Append accumulates text
		require.Len(t, msg.Content, 1, "Should have one content item (text)")
		expectedTextContent := content.FromText("Okay, I can do that.")
		assert.Equal(t, expectedTextContent, msg.Content, "Accumulated text content mismatch")

		// Check captured text parts during iteration
		assert.Equal(t, []string{"Okay, I ", "can do that."}, capturedTextParts, "Captured text parts mismatch")

		// Check tool call part
		require.Len(t, msg.ToolCalls, 1, "Should have one tool call")
		finalToolCallInMsg := msg.ToolCalls[0]
		assert.Equal(t, "toolu_04", finalToolCallInMsg.ID, "Final message tool call ID mismatch")
		assert.Equal(t, "getDiagnostics", finalToolCallInMsg.Name, "Final message tool call name mismatch")
		assert.JSONEq(t, `{}`, string(finalToolCallInMsg.Arguments), "Final message tool call arguments should be '{}'")

		// Check captured tool call state
		assert.Equal(t, "toolu_04", finalToolCall.ID, "Captured tool call ID mismatch")
		assert.Equal(t, "getDiagnostics", finalToolCall.Name, "Captured tool call name mismatch")
		assert.JSONEq(t, `{}`, string(finalToolCall.Arguments), "Captured tool call arguments should be '{}'")
	})

	t.Run("Error Event Handling", func(t *testing.T) {
		var streamContent strings.Builder
		errMsg := "Something went wrong"
		errType := "internal_error"

		streamContent.WriteString(sseEvent(streamEvent{Type: "message_start", Message: &messageEvent{Role: "assistant"}}))
		// Simulate an error event
		streamContent.WriteString(sseEvent(streamEvent{
			Type: "error",
			Error: &errorInfo{
				Type:    errType,
				Message: errMsg,
			},
		}))
		// Anthropic might send message_stop even after error, depends on error type
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_stop"}))

		stream := newTestAnthropicStream(context.Background(), "claude-3-haiku", streamContent.String())
		var yieldedStatuses []llms.StreamStatus

		iter := stream.Iter()
		iter(func(status llms.StreamStatus) bool {
			yieldedStatuses = append(yieldedStatuses, status)
			return true // Keep iterating even if error is processed internally
		})

		require.Error(t, stream.Err(), "Stream iteration should have resulted in an error")
		assert.Contains(t, stream.Err().Error(), errMsg, "Error message should contain the API error message")
		assert.Contains(t, stream.Err().Error(), errType, "Error message should contain the API error type")
		// Note: Depending on exactly when the error is detected vs yielded, statuses might be non-empty.
		// Let's check it *doesn't* contain statuses *after* the point the error should occur.
		// An error event should immediately stop processing and prevent further yields.
		assert.Empty(t, yieldedStatuses, "No statuses should be yielded in this stream containing only start and error")
	})

	t.Run("Stream Parsing Error - Immediate", func(t *testing.T) {
		// *** FIX: Test invalid JSON immediately after message_start ***
		streamContent := strings.Builder{}
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_start", Message: &messageEvent{Role: "assistant"}}))
		streamContent.WriteString("data: invalid json\n\n") // Invalid data right away

		stream := newTestAnthropicStream(context.Background(), "claude-3-haiku", streamContent.String())
		var yieldedStatuses []llms.StreamStatus

		iter := stream.Iter()
		iter(func(status llms.StreamStatus) bool {
			yieldedStatuses = append(yieldedStatuses, status)
			return true
		})

		require.Error(t, stream.Err(), "Stream iteration should fail on invalid JSON")
		assert.Contains(t, stream.Err().Error(), "error unmarshalling event", "Error message should indicate unmarshalling failure")
		// Check that *no* statuses were yielded because the error happened on the first data line
		assert.Empty(t, yieldedStatuses, "No statuses should be yielded when the first data event is invalid")
	})

	t.Run("Stream Parsing Error - After Valid Event", func(t *testing.T) {
		// Test invalid JSON *after* a valid, yield-producing event
		streamContent := strings.Builder{}
		streamContent.WriteString(sseEvent(streamEvent{Type: "message_start", Message: &messageEvent{Role: "assistant"}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_start", Index: 0, ContentBlock: &contentBlock{Type: "text"}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_delta", Index: 0, Delta: delta{Type: "text_delta", Text: "Hello"}}))
		streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_stop", Index: 0}))
		streamContent.WriteString("data: invalid json\n\n") // Add invalid data after valid events

		stream := newTestAnthropicStream(context.Background(), "claude-3-haiku", streamContent.String())
		var yieldedStatuses []llms.StreamStatus
		iter := stream.Iter()
		iter(func(status llms.StreamStatus) bool {
			yieldedStatuses = append(yieldedStatuses, status)
			return true
		})

		require.Error(t, stream.Err(), "Stream iteration should fail on invalid JSON")
		assert.Contains(t, stream.Err().Error(), "error unmarshalling event", "Error message should indicate unmarshalling failure")
		// Should have yielded the text status *before* hitting the error
		assert.Equal(t, []llms.StreamStatus{llms.StreamStatusText}, yieldedStatuses, "Should yield status for valid events before error")
	})
}

// TestAnthropicRedactedThinkingRoundTrip pins the redacted_thinking "data" blob
// as an opaque token: Anthropic has to receive on replay exactly the string it
// sent, so the stream stores it as-is instead of decoding and re-encoding it.
// The fixture is deliberately not decodable as standard base64, so reintroducing
// a decode/re-encode step fails here instead of silently corrupting the token.
func TestAnthropicRedactedThinkingRoundTrip(t *testing.T) {
	const token = "EroBCkYIBBgCKkDvRedacted_Thinking-BlobEgz"

	var streamContent strings.Builder
	streamContent.WriteString(sseEvent(streamEvent{
		Type:    "message_start",
		Message: &messageEvent{Role: "assistant"},
	}))
	streamContent.WriteString(sseEvent(streamEvent{
		Type:         "content_block_start",
		Index:        0,
		ContentBlock: &contentBlock{Type: "redacted_thinking", Data: token},
	}))
	streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_stop", Index: 0}))
	streamContent.WriteString(sseEvent(streamEvent{Type: "message_stop"}))

	stream := newTestAnthropicStream(context.Background(), "claude-opus-4-6", streamContent.String())
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	thought, ok := stream.Message().Content[0].(*content.Thought)
	require.True(t, ok)
	assert.Equal(t, token, thought.Encrypted)

	apiContent, err := contentFromLLM(stream.Message().Content)
	require.NoError(t, err)
	require.Len(t, apiContent, 1)
	assert.Equal(t, "redacted_thinking", apiContent[0].Type)
	assert.Equal(t, token, apiContent[0].Data)
}

// TestAnthropicEmptyThinkingRoundTrip pins that a thinking block whose text
// came back empty is replayed with an empty "thinking" field next to its
// signature. The API returns such blocks (display "omitted", or a summary that
// came back blank) and rejects the whole request when the field is left out,
// which leaves every later turn of the conversation failing the same way.
func TestAnthropicEmptyThinkingRoundTrip(t *testing.T) {
	const signature = "EqQBCkYIBBgCKkBEmptyThinkingSignature"

	var streamContent strings.Builder
	streamContent.WriteString(sseEvent(streamEvent{
		Type:    "message_start",
		Message: &messageEvent{Role: "assistant"},
	}))
	streamContent.WriteString(sseEvent(streamEvent{
		Type:         "content_block_start",
		Index:        0,
		ContentBlock: &contentBlock{Type: "thinking"},
	}))
	streamContent.WriteString(sseEvent(streamEvent{
		Type:  "content_block_delta",
		Index: 0,
		Delta: delta{Type: "signature_delta", Signature: signature},
	}))
	streamContent.WriteString(sseEvent(streamEvent{Type: "content_block_stop", Index: 0}))
	streamContent.WriteString(sseEvent(streamEvent{Type: "message_stop"}))

	stream := newTestAnthropicStream(context.Background(), "claude-opus-4-7", streamContent.String())
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	thought, ok := stream.Message().Content[0].(*content.Thought)
	require.True(t, ok)
	assert.Empty(t, thought.Text)
	assert.Equal(t, signature, thought.Signature)

	apiContent, err := contentFromLLM(stream.Message().Content)
	require.NoError(t, err)
	encoded, err := json.Marshal(apiContent)
	require.NoError(t, err)
	assert.JSONEq(t, `[{"type":"thinking","thinking":"","signature":"`+signature+`"}]`, string(encoded))
}

func TestContentFromLLMEdgeCases(t *testing.T) {
	t.Run("Empty Text Content", func(t *testing.T) {
		llmContent := content.FromText("")
		apiContent, err := contentFromLLM(llmContent)
		require.NoError(t, err)
		require.Len(t, apiContent, 0, "Empty text should result in an empty content list from contentFromLLM")
	})

	t.Run("Whitespace Only Text Content", func(t *testing.T) {
		llmContent := content.FromText("   \n\t ")
		apiContent, err := contentFromLLM(llmContent)
		require.NoError(t, err)
		require.Len(t, apiContent, 0, "Whitespace-only text should result in an empty content list from contentFromLLM")
	})

	t.Run("JSON Content", func(t *testing.T) {
		jsonValue := `{"key": "value", "num": 1}`
		llmContent := content.FromRawJSON(json.RawMessage(jsonValue))
		apiContent, err := contentFromLLM(llmContent)
		require.NoError(t, err)
		require.Len(t, apiContent, 1)
		assert.Equal(t, "text", apiContent[0].Type)
		assert.Equal(t, jsonValue, apiContent[0].Text, "JSON content should be converted to text")
	})

	// Add more edge cases for contentFromLLM if needed (e.g., invalid image data URI)
}

func TestMessageFromLLMEdgeCases(t *testing.T) {
	t.Run("Assistant Message No Tool Calls", func(t *testing.T) {
		llmMsg := llms.Message{
			Role:    "assistant",
			Content: content.FromText("Just text."),
		}
		apiMsg, err := messageFromLLM(llmMsg)
		require.NoError(t, err)
		assert.Equal(t, "assistant", apiMsg.Role)
		require.Len(t, apiMsg.Content, 1)
		assert.Equal(t, "text", apiMsg.Content[0].Type)
		assert.Equal(t, "Just text.", apiMsg.Content[0].Text)
		// Ensure ToolUse specific fields are absent or nil for text blocks
		assert.Nil(t, apiMsg.Content[0].Input, "Input should be nil for text content")
		assert.Empty(t, apiMsg.Content[0].ID, "ID should be empty for text content")
		assert.Empty(t, apiMsg.Content[0].Name, "Name should be empty for text content")
	})

	t.Run("Tool Message Content", func(t *testing.T) {
		llmMsg := llms.Message{
			Role:       "tool",
			ToolCallID: "toolu_test_123",
			Content:    content.Textf("Tool result text"),
		}
		apiMsg, err := messageFromLLM(llmMsg)
		require.NoError(t, err)
		assert.Equal(t, "user", apiMsg.Role, "Tool result message should have role 'user'")
		require.Len(t, apiMsg.Content, 1, "Tool result message should have one content item")
		toolResultItem := apiMsg.Content[0]
		assert.Equal(t, "tool_result", toolResultItem.Type, "Content type should be 'tool_result'")
		assert.Equal(t, "toolu_test_123", toolResultItem.ToolUseID, "ToolUseID should match")
		require.NotNil(t, toolResultItem.Content, "Inner content should not be nil")
		require.Len(t, toolResultItem.Content, 1, "Inner content should have one item")
		innerContentItem := toolResultItem.Content[0]
		assert.Equal(t, "text", innerContentItem.Type, "Inner content item type should be text")
		assert.Equal(t, "Tool result text", innerContentItem.Text, "Inner content text mismatch")
	})

	t.Run("Tool Message with JSON Content", func(t *testing.T) {
		jsonResult := `{"status": "ok", "value": 42}`
		llmMsg := llms.Message{
			Role:       "tool",
			ToolCallID: "toolu_json_456",
			Content:    content.FromRawJSON(json.RawMessage(jsonResult)),
		}
		apiMsg, err := messageFromLLM(llmMsg)
		require.NoError(t, err)
		assert.Equal(t, "user", apiMsg.Role)
		require.Len(t, apiMsg.Content, 1)
		toolResultItem := apiMsg.Content[0]
		assert.Equal(t, "tool_result", toolResultItem.Type)
		assert.Equal(t, "toolu_json_456", toolResultItem.ToolUseID)
		require.Len(t, toolResultItem.Content, 1)
		innerContentItem := toolResultItem.Content[0]
		// Check anthropic.go: JSON content becomes a text block
		assert.Equal(t, "text", innerContentItem.Type)
		assert.Equal(t, jsonResult, innerContentItem.Text)
	})

	t.Run("Assistant Message With Tool Calls", func(t *testing.T) {
		llmMsg := llms.Message{
			Role:    "assistant",
			Content: content.FromText("Thinking..."), // Optional preceding text
			ToolCalls: []llms.ToolCall{
				{ID: "t_1", Name: "toolA", Arguments: json.RawMessage(`{"a":1}`)},
				{ID: "t_2", Name: "toolB", Arguments: json.RawMessage(`{}`)},
			},
		}
		apiMsg, err := messageFromLLM(llmMsg)
		require.NoError(t, err)
		assert.Equal(t, "assistant", apiMsg.Role)
		// Check the logic in messageFromLLM: it appends tool_use blocks after content blocks
		require.Len(t, apiMsg.Content, 3, "Expected 1 text + 2 tool_use content items")

		// Check text part (index 0)
		assert.Equal(t, "text", apiMsg.Content[0].Type)
		assert.Equal(t, "Thinking...", apiMsg.Content[0].Text)

		// Check first tool_use part (index 1)
		assert.Equal(t, "tool_use", apiMsg.Content[1].Type)
		assert.Equal(t, "t_1", apiMsg.Content[1].ID)
		assert.Equal(t, "toolA", apiMsg.Content[1].Name)
		require.NotNil(t, apiMsg.Content[1].Input, "Input should not be nil for tool_use")
		assert.JSONEq(t, `{"a":1}`, string(apiMsg.Content[1].Input))

		// Check second tool_use part (index 2)
		assert.Equal(t, "tool_use", apiMsg.Content[2].Type)
		assert.Equal(t, "t_2", apiMsg.Content[2].ID)
		assert.Equal(t, "toolB", apiMsg.Content[2].Name)
		require.NotNil(t, apiMsg.Content[2].Input, "Input should not be nil for tool_use")
		assert.JSONEq(t, `{}`, string(apiMsg.Content[2].Input))
	})
}

// mockTokenSource returns a dummy OAuth2 token for testing Vertex AI code paths.
type mockTokenSource struct{}

func (m *mockTokenSource) Token() (*oauth2.Token, error) {
	return &oauth2.Token{AccessToken: "test-token"}, nil
}

func TestAnthropic_BetaPlacement(t *testing.T) {
	betas := []string{
		"fine-grained-tool-streaming-2025-05-14",
		"interleaved-thinking-2025-05-14",
		"extended-cache-ttl-2025-04-11",
		"context-1m-2025-08-07",
	}

	// Capture both headers and body from the request.
	type captured struct {
		Headers http.Header
		Body    map[string]any
	}
	captureCh := make(chan captured, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		captureCh <- captured{Headers: r.Header.Clone(), Body: body}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\"}}\n\n"))
		_, _ = w.Write([]byte("data: {\"type\":\"message_stop\"}\n\n"))
	}))
	defer ts.Close()

	t.Run("Direct Anthropic sends betas as HTTP headers", func(t *testing.T) {
		m := New("test-key", "claude-sonnet-4-6").WithEndpoint(ts.URL, "Test")
		for _, b := range betas {
			m.WithBeta(b)
		}
		stream := m.Generate(context.Background(), nil, nil, nil, nil)
		// Drain the stream.
		iter := stream.Iter()
		iter(func(_ llms.StreamStatus) bool { return true })
		require.NoError(t, stream.Err())

		cap := <-captureCh

		// Headers should contain all betas.
		headerBetas := cap.Headers.Values("Anthropic-Beta")
		assert.ElementsMatch(t, betas, headerBetas, "All betas should be in HTTP headers for direct Anthropic")

		// Body should NOT contain anthropic_beta.
		_, hasBetaInBody := cap.Body["anthropic_beta"]
		assert.False(t, hasBetaInBody, "Body should not contain anthropic_beta for direct Anthropic")
	})

	t.Run("Vertex AI sends betas as body param, not headers", func(t *testing.T) {
		m := New("", "claude-sonnet-4-6").
			WithVertexAI(&mockTokenSource{}, "test-project", "us-east5")
		// Override endpoint to point to our test server.
		m.endpoint = ts.URL
		for _, b := range betas {
			m.WithBeta(b)
		}
		stream := m.Generate(context.Background(), nil, nil, nil, nil)
		iter := stream.Iter()
		iter(func(_ llms.StreamStatus) bool { return true })
		require.NoError(t, stream.Err())

		cap := <-captureCh

		// Headers should NOT contain any betas.
		headerBetas := cap.Headers.Values("Anthropic-Beta")
		assert.Empty(t, headerBetas, "Vertex AI should NOT send betas as HTTP headers")

		// Body should contain anthropic_beta with all betas.
		bodyBetas, ok := cap.Body["anthropic_beta"]
		require.True(t, ok, "Vertex AI body should contain anthropic_beta")
		betaSlice, ok := bodyBetas.([]any)
		require.True(t, ok, "anthropic_beta should be an array")
		var bodyBetaStrings []string
		for _, b := range betaSlice {
			bodyBetaStrings = append(bodyBetaStrings, b.(string))
		}
		assert.ElementsMatch(t, betas, bodyBetaStrings, "All betas should be in body for Vertex AI")

		// Also verify anthropic_version is in the body (existing behavior).
		assert.Equal(t, "vertex-2023-10-16", cap.Body["anthropic_version"], "Vertex should include anthropic_version in body")
	})
}

func TestAnthropic_ThinkingPayload(t *testing.T) {
	payloadCh := make(chan map[string]any, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		payloadCh <- body
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\"}}\n\n"))
		_, _ = w.Write([]byte("data: {\"type\":\"message_stop\"}\n\n"))
	}))
	defer ts.Close()

	drain := func(t *testing.T, m *Model) {
		t.Helper()
		stream := m.Generate(context.Background(), nil, nil, nil, nil)
		iter := stream.Iter()
		iter(func(_ llms.StreamStatus) bool { return true })
		require.NoError(t, stream.Err())
	}

	t.Run("No thinking set -> no thinking field", func(t *testing.T) {
		m := New("key", "claude-opus-4-7").WithEndpoint(ts.URL, "Test")
		drain(t, m)
		body := <-payloadCh
		_, ok := body["thinking"]
		assert.False(t, ok, "thinking field should be absent")
	})

	t.Run("Adaptive thinking only -> type adaptive, no display", func(t *testing.T) {
		m := New("key", "claude-opus-4-7").WithEndpoint(ts.URL, "Test").WithAdaptiveThinking()
		drain(t, m)
		body := <-payloadCh
		thinking, ok := body["thinking"].(map[string]any)
		require.True(t, ok, "thinking should be an object")
		assert.Equal(t, "adaptive", thinking["type"])
		_, hasDisplay := thinking["display"]
		assert.False(t, hasDisplay, "display should be absent when not set")
	})

	t.Run("Adaptive thinking with summarized display", func(t *testing.T) {
		m := New("key", "claude-opus-4-7").WithEndpoint(ts.URL, "Test").
			WithAdaptiveThinking().
			WithThinkingDisplay(ThinkingDisplaySummarized)
		drain(t, m)
		body := <-payloadCh
		thinking, ok := body["thinking"].(map[string]any)
		require.True(t, ok, "thinking should be an object")
		assert.Equal(t, "adaptive", thinking["type"])
		assert.Equal(t, "summarized", thinking["display"])
	})

	t.Run("Extended thinking with omitted display", func(t *testing.T) {
		m := New("key", "claude-sonnet-4-6").WithEndpoint(ts.URL, "Test").
			WithThinking(2048).
			WithThinkingDisplay(ThinkingDisplayOmitted)
		drain(t, m)
		body := <-payloadCh
		thinking, ok := body["thinking"].(map[string]any)
		require.True(t, ok, "thinking should be an object")
		assert.Equal(t, "enabled", thinking["type"])
		assert.Equal(t, float64(2048), thinking["budget_tokens"])
		assert.Equal(t, "omitted", thinking["display"])
	})

	t.Run("WithThinkingDisplay without thinking -> no thinking field", func(t *testing.T) {
		m := New("key", "claude-opus-4-7").WithEndpoint(ts.URL, "Test").
			WithThinkingDisplay(ThinkingDisplaySummarized)
		drain(t, m)
		body := <-payloadCh
		_, ok := body["thinking"]
		assert.False(t, ok, "thinking field should be absent without thinking mode enabled")
	})
}

func TestAnthropic_ToolChoice_Mapping(t *testing.T) {
	// Build toolbox with two tools
	weatherSchema := tools.FunctionSchema{Name: "get_weather", Description: "Weather", Parameters: tools.ValueSchema{Type: "object"}}
	timeSchema := tools.FunctionSchema{Name: "get_time", Description: "Time", Parameters: tools.ValueSchema{Type: "object"}}
	tb := tools.Box(
		tools.External("Weather", &weatherSchema, func(r tools.Runner, params json.RawMessage) tools.Result { return tools.SuccessFromString("ok") }),
		tools.External("Time", &timeSchema, func(r tools.Runner, params json.RawMessage) tools.Result { return tools.SuccessFromString("ok") }),
	)

	// Test server to capture payload
	payloadCh := make(chan map[string]any, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var m map[string]any
		_ = json.NewDecoder(r.Body).Decode(&m)
		payloadCh <- m
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\"}}\n\n"))
		_, _ = w.Write([]byte("data: {\"type\":\"message_stop\"}\n\n"))
	}))
	defer ts.Close()

	t.Run("AllowOnly non-empty filters tools and sets auto", func(t *testing.T) {
		tb.Choice = tools.AllowOnly("get_weather")
		m := New("key", "claude-3-sonnet")
		m.WithEndpoint(ts.URL, "Test")
		stream := m.Generate(context.Background(), nil, nil, tb, nil)
		require.NoError(t, stream.Err())
		payload := <-payloadCh
		toolsArr := payload["tools"].([]any)
		require.Len(t, toolsArr, 1)
		first := toolsArr[0].(map[string]any)
		assert.Equal(t, "get_weather", first["name"])
		tc := payload["tool_choice"].(map[string]any)
		assert.Equal(t, "auto", tc["type"])
	})

	t.Run("RequireOneOf single -> force tool", func(t *testing.T) {
		tb.Choice = tools.RequireOneOf("get_time")
		m := New("key", "claude-3-sonnet")
		m.WithEndpoint(ts.URL, "Test")
		_ = m.Generate(context.Background(), nil, nil, tb, nil)
		payload := <-payloadCh
		toolsArr := payload["tools"].([]any)
		require.Len(t, toolsArr, 2)
		tc := payload["tool_choice"].(map[string]any)
		assert.Equal(t, "tool", tc["type"])
		assert.Equal(t, "get_time", tc["name"])
	})

	t.Run("RequireOneOf multiple -> filter allowed and any", func(t *testing.T) {
		tb.Choice = tools.RequireOneOf("get_time", "get_weather")
		m := New("key", "claude-3-sonnet")
		m.WithEndpoint(ts.URL, "Test")
		_ = m.Generate(context.Background(), nil, nil, tb, nil)
		payload := <-payloadCh
		toolsArr := payload["tools"].([]any)
		require.Len(t, toolsArr, 2)
		names := map[string]bool{}
		for _, it := range toolsArr {
			names[it.(map[string]any)["name"].(string)] = true
		}
		assert.True(t, names["get_time"])
		assert.True(t, names["get_weather"])
		tc := payload["tool_choice"].(map[string]any)
		assert.Equal(t, "any", tc["type"])
	})

	t.Run("AllowOnly empty -> none", func(t *testing.T) {
		tb.Choice = tools.AllowOnly()
		m := New("key", "claude-3-sonnet")
		m.WithEndpoint(ts.URL, "Test")
		_ = m.Generate(context.Background(), nil, nil, tb, nil)
		payload := <-payloadCh
		tc := payload["tool_choice"].(map[string]any)
		assert.Equal(t, "none", tc["type"])
	})
}

// A document goes in a "document" block, which Anthropic reads a PDF from;
// an image block with a PDF in it is refused.
func TestContentFromLLM_EncodesDocuments(t *testing.T) {
	cl, err := contentFromLLM(content.Content{
		&content.DocumentURL{URL: "data:application/pdf;base64,JVBERi0=", Filename: "menu.pdf"},
		&content.DocumentURL{URL: "https://example.com/files/report.pdf"},
	})
	require.NoError(t, err)
	require.Len(t, cl, 2)
	assert.Equal(t, "document", cl[0].Type)
	assert.Equal(t, "menu.pdf", cl[0].Title)
	assert.Equal(t, &source{Type: "base64", MediaType: "application/pdf", Data: "JVBERi0="}, cl[0].Source)
	assert.Equal(t, "document", cl[1].Type)
	assert.Equal(t, &source{Type: "url", URL: "https://example.com/files/report.pdf"}, cl[1].Source)
}

func TestGenerate_UnsupportedContentReturnsStreamError(t *testing.T) {
	m := New("key", "claude-3-sonnet")

	stream := m.Generate(context.Background(), nil, []llms.Message{{
		Role: "user",
		Content: content.Content{
			&content.VideoURL{URL: "https://example.com/clip.mp4", MimeType: "video/mp4"},
		},
	}}, nil, nil)

	require.Error(t, stream.Err())
	assert.Contains(t, stream.Err().Error(), "unsupported content item type *content.VideoURL")
}

func TestGenerate_UnsupportedToolGrammarReturnsStreamError(t *testing.T) {
	m := New("key", "claude-3-sonnet")
	tb := tools.Box(tools.FuncGrammar(tools.Text(), "Raw Text", "Raw text tool", "raw_text", func(r tools.Runner, input string) tools.Result {
		return tools.SuccessFromString("ok")
	}))

	stream := m.Generate(context.Background(), nil, nil, tb, nil)

	require.Error(t, stream.Err())
	assert.Contains(t, stream.Err().Error(), "unsupported tool grammar type tools.TextGrammar")
}

// OpenRouter's Messages endpoint refuses a key past its own spending limit
// with 403 and names that limit in metadata.limit_source; a moderation refusal
// shares the 403 but names no limit.
func TestGenerate_ErrorKeepsGatewayLimitSource(t *testing.T) {
	cases := []struct {
		name        string
		body        string
		limitSource string
	}{
		{"key limit", `{"type":"error","error":{"type":"permission_error","message":"Key limit exceeded (weekly limit).","metadata":{"limit_source":"openrouter_key_limit"}}}`, "openrouter_key_limit"},
		{"moderation", `{"type":"error","error":{"type":"permission_error","message":"This request contains prohibited content."}}`, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(http.StatusForbidden)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer ts.Close()

			stream := New("key", "claude-opus-4-7").WithEndpoint(ts.URL, "Test").Generate(context.Background(), nil, nil, nil, nil)
			var httpErr *llms.HTTPError
			require.ErrorAs(t, stream.Err(), &httpErr)
			assert.Equal(t, http.StatusForbidden, httpErr.StatusCode)
			assert.Equal(t, "permission_error", httpErr.ErrorType)
			assert.Equal(t, tc.limitSource, httpErr.Metadata.LimitSource)
		})
	}
}
