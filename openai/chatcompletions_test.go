package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMessagesFromLLM_OpenAI(t *testing.T) {
	testCases := []struct {
		name     string
		input    llms.Message
		expected []Message
	}{
		{
			name: "User message - text only",
			input: llms.Message{
				Role:    "user",
				Content: content.FromText("Hello there"),
			},
			expected: []Message{
				{
					Role: "user",
					Content: ContentList{
						{Type: "text", Text: ptr("Hello there")},
					},
				},
			},
		},
		{
			name: "User message - text and image",
			input: llms.Message{
				Role:    "user",
				Content: content.FromTextAndImage("Look at this:", "data:image/png;base64,abc"),
			},
			expected: []Message{
				{
					Role: "user",
					Content: ContentList{
						{Type: "text", Text: ptr("Look at this:")},
						{Type: "image_url", ImageURL: &imageURL{URL: "data:image/png;base64,abc", Detail: "auto"}},
					},
				},
			},
		},
		{
			name: "User message - text and audio",
			input: llms.Message{
				Role: "user",
				Content: content.Content{
					&content.Text{Text: "Listen to this:"},
					&content.AudioURL{URL: "data:audio/mpeg;base64,YWJj"},
				},
			},
			expected: []Message{
				{
					Role: "user",
					Content: ContentList{
						{Type: "text", Text: ptr("Listen to this:")},
						{Type: "input_audio", InputAudio: &inputAudio{Data: "YWJj", Format: "mp3"}},
					},
				},
			},
		},
		{
			name: "User message - text and video",
			input: llms.Message{
				Role: "user",
				Content: content.Content{
					&content.Text{Text: "Look at this:"},
					&content.VideoURL{URL: "data:video/mp4;base64,abc", MimeType: "video/mp4"},
				},
			},
			expected: []Message{
				{
					Role: "user",
					Content: ContentList{
						{Type: "text", Text: ptr("Look at this:")},
						{Type: "video_url", VideoURL: &videoURL{URL: "data:video/mp4;base64,abc"}},
					},
				},
			},
		},
		{
			name: "Assistant message - text only",
			input: llms.Message{
				Role:    "assistant",
				Content: content.FromText("I am here to help."),
			},
			expected: []Message{
				{
					Role: "assistant",
					Content: ContentList{
						{Type: "text", Text: ptr("I am here to help.")},
					},
				},
			},
		},
		{
			name: "Assistant message - with tool call",
			input: llms.Message{
				Role: "assistant",
				ToolCalls: []llms.ToolCall{
					{ID: "call_123", Name: "get_weather", Arguments: json.RawMessage(`{"location": "Paris"}`)},
				},
				Content: content.FromText("Okay, getting weather."), // Content often empty but test just in case
			},
			expected: []Message{
				{
					Role: "assistant",
					Content: ContentList{ // Ensure content is still converted
						{Type: "text", Text: ptr("Okay, getting weather.")},
					},
					ToolCalls: []toolCall{
						{ID: "call_123", Type: "function", Function: &toolCallFunction{Name: "get_weather", Arguments: `{"location": "Paris"}`}},
					},
				},
			},
		},
		{
			name: "Assistant message - with tool call and empty content",
			input: llms.Message{
				Role: "assistant",
				ToolCalls: []llms.ToolCall{
					{ID: "call_456", Name: "web_search", Arguments: json.RawMessage(`{"query": "OpenAI"}`)},
				},
				Content: content.Content{}, // Empty content
			},
			expected: []Message{
				{
					Role:    "assistant",
					Content: nil, // Content should be nil so it's omitted from JSON
					ToolCalls: []toolCall{
						{ID: "call_456", Type: "function", Function: &toolCallFunction{Name: "web_search", Arguments: `{"query": "OpenAI"}`}},
					},
				},
			},
		},
		{
			name: "Assistant message - with custom tool call metadata",
			input: llms.Message{
				Role:    "assistant",
				Content: content.Content{},
				ToolCalls: []llms.ToolCall{
					{
						ID:        "call_custom",
						Name:      "custom_tool",
						Arguments: json.RawMessage("custom input"),
						Metadata:  map[string]string{"openai:item_type": "custom"},
					},
				},
			},
			expected: []Message{
				{
					Role:    "assistant",
					Content: nil,
					ToolCalls: []toolCall{
						{ID: "call_custom", Type: "custom", Custom: &customToolCall{Name: "custom_tool", Input: ptr("custom input")}},
					},
				},
			},
		},
		{
			name: "Tool result - JSON only",
			input: llms.Message{
				Role:       "tool",
				ToolCallID: "call_123",
				Content:    content.FromRawJSON(json.RawMessage(`{"temp": 25}`)),
			},
			expected: []Message{
				{
					Role:       "tool",
					ToolCallID: "call_123",
					Content:    ContentList{{Type: "text", Text: ptr(`{"temp": 25}`)}}, // Result stringified
				},
			},
		},
		{
			name: "Tool result - Text only (converted to string)",
			input: llms.Message{
				Role:       "tool",
				ToolCallID: "call_456",
				Content:    content.FromText("Command executed successfully"),
			},
			expected: []Message{
				{
					Role:       "tool",
					ToolCallID: "call_456",
					Content:    ContentList{{Type: "text", Text: ptr("Command executed successfully")}},
				},
			},
		},
		{
			name: "Tool result - error wraps text in error JSON",
			input: llms.Message{
				Role:       "tool",
				ToolCallID: "call_err1",
				Content:    content.FromText("connection refused"),
				IsError:    true,
			},
			expected: []Message{
				{
					Role:       "tool",
					ToolCallID: "call_err1",
					Content:    ContentList{{Type: "text", Text: ptr(`{"error":"connection refused"}`)}},
				},
			},
		},
		{
			name: "Tool result - error passes error-keyed JSON through unchanged",
			input: llms.Message{
				Role:       "tool",
				ToolCallID: "call_err2",
				Content:    content.FromRawJSON(json.RawMessage(`{"error": "connection refused"}`)),
				IsError:    true,
			},
			expected: []Message{
				{
					Role:       "tool",
					ToolCallID: "call_err2",
					Content:    ContentList{{Type: "text", Text: ptr(`{"error": "connection refused"}`)}},
				},
			},
		},
		{
			name: "Tool result - error wraps JSON without error key",
			input: llms.Message{
				Role:       "tool",
				ToolCallID: "call_err3",
				Content:    content.FromRawJSON(json.RawMessage(`{"status":"failed"}`)),
				IsError:    true,
			},
			expected: []Message{
				{
					Role:       "tool",
					ToolCallID: "call_err3",
					Content:    ContentList{{Type: "text", Text: ptr(`{"error":{"status":"failed"}}`)}},
				},
			},
		},
		{
			name: "Tool result - JSON primary + Text secondary",
			input: llms.Message{
				Role:       "tool",
				ToolCallID: "call_789",
				Content: content.Content{ // Multi-part content
					&content.JSON{Data: json.RawMessage(`{"status": "done"}`)},
					&content.Text{Text: "Process finished."},
				},
			},
			expected: []Message{
				{ // Primary tool result message
					Role:       "tool",
					ToolCallID: "call_789",
					Content:    ContentList{{Type: "text", Text: ptr(`{"status": "done"}`)}},
				},
				{ // Secondary user message for the extra text
					Role: "user",
					Content: ContentList{
						{Type: "text", Text: ptr("Process finished.")},
					},
				},
			},
		},
		{
			name: "Tool result - JSON primary + Image secondary",
			input: llms.Message{
				Role:       "tool",
				ToolCallID: "call_abc",
				Content: content.Content{ // Multi-part content
					&content.JSON{Data: json.RawMessage(`{"plot_generated": true}`)},
					&content.ImageURL{URL: "data:image/png;base64,xyz"},
				},
			},
			expected: []Message{
				{ // Primary tool result message
					Role:       "tool",
					ToolCallID: "call_abc",
					Content:    ContentList{{Type: "text", Text: ptr(`{"plot_generated": true}`)}},
				},
				{ // Secondary user message for the extra image
					Role: "user",
					Content: ContentList{
						{Type: "image_url", ImageURL: &imageURL{URL: "data:image/png;base64,xyz", Detail: "auto"}},
					},
				},
			},
		},
		{
			name:     "Empty message",
			input:    llms.Message{Role: "user", Content: nil},
			expected: []Message{}, // Should produce no message if content and tool calls are empty
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			actual := MessagesFromLLM(tc.input)
			assert.Equal(t, len(tc.expected), len(actual), "Number of messages mismatch")

			// Use require for slice length check before iterating
			require.Equal(t, len(tc.expected), len(actual), "Number of messages mismatch")

			for i := range tc.expected {
				// Compare Role and ToolCallID directly
				assert.Equal(t, tc.expected[i].Role, actual[i].Role, "Role mismatch in message %d", i)
				assert.Equal(t, tc.expected[i].ToolCallID, actual[i].ToolCallID, "ToolCallID mismatch in message %d", i)

				// Compare Content (contentList)
				assert.Equal(t, len(tc.expected[i].Content), len(actual[i].Content), "Content length mismatch in message %d", i)
				require.Equal(t, len(tc.expected[i].Content), len(actual[i].Content), "Content length mismatch in message %d", i)
				for j := range tc.expected[i].Content {
					assert.Equal(t, tc.expected[i].Content[j], actual[i].Content[j], "Content mismatch at index %d in message %d", j, i)
				}

				// Compare ToolCalls ([]toolCall)
				assert.Equal(t, len(tc.expected[i].ToolCalls), len(actual[i].ToolCalls), "ToolCalls length mismatch in message %d", i)
				require.Equal(t, len(tc.expected[i].ToolCalls), len(actual[i].ToolCalls), "ToolCalls length mismatch in message %d", i)
				for j := range tc.expected[i].ToolCalls {
					// Compare individual toolCall fields
					assert.Equal(t, tc.expected[i].ToolCalls[j].ID, actual[i].ToolCalls[j].ID, "ToolCall ID mismatch at index %d in message %d", j, i)
					assert.Equal(t, tc.expected[i].ToolCalls[j].Type, actual[i].ToolCalls[j].Type, "ToolCall Type mismatch at index %d in message %d", j, i)
					if tc.expected[i].ToolCalls[j].Function != nil && actual[i].ToolCalls[j].Function != nil {
						assert.Equal(t, tc.expected[i].ToolCalls[j].Function.Name, actual[i].ToolCalls[j].Function.Name, "ToolCall Function Name mismatch at index %d in message %d", j, i)
						// Use JSONEq for arguments as order might not matter
						assert.JSONEq(t, tc.expected[i].ToolCalls[j].Function.Arguments, actual[i].ToolCalls[j].Function.Arguments, "ToolCall Function Arguments mismatch at index %d in message %d", j, i)
					} else if tc.expected[i].ToolCalls[j].Function != nil || actual[i].ToolCalls[j].Function != nil {
						assert.Failf(t, "ToolCall Function nil mismatch", "Expected Function nil: %v, Actual Function nil: %v at index %d in message %d",
							tc.expected[i].ToolCalls[j].Function == nil, actual[i].ToolCalls[j].Function == nil, j, i)
					}
				}
			}
		})
	}
}

// Helper function to get a pointer to a string
func ptr(s string) *string {
	return &s
}

func TestMessagesFromLLMWithOptions_CacheControlPromptHintsOnToolResults(t *testing.T) {
	messages := MessagesFromLLMWithOptions(llms.Message{
		Role:       "tool",
		ToolCallID: "call_123",
		Content: content.Content{
			&content.Text{Text: "Command executed successfully"},
			&content.CacheHint{Duration: "short"},
		},
	}, chatMessageEncodingOptions{cacheControlPromptHints: true})

	require.Len(t, messages, 1)
	require.Len(t, messages[0].Content, 1)
	assert.Equal(t, "tool", messages[0].Role)
	assert.Equal(t, "call_123", messages[0].ToolCallID)
	assert.Equal(t, &CacheControl{Type: "ephemeral"}, messages[0].Content[0].CacheControl)
}

func TestMessagesFromLLMWithOptions_CacheControlPromptHintsOnToolResultsWithLongTTL(t *testing.T) {
	messages := MessagesFromLLMWithOptions(llms.Message{
		Role:       "tool",
		ToolCallID: "call_123",
		Content: content.Content{
			&content.Text{Text: "Command executed successfully"},
			&content.CacheHint{Duration: "long"},
		},
	}, chatMessageEncodingOptions{cacheControlPromptHints: true})

	require.Len(t, messages, 1)
	require.Len(t, messages[0].Content, 1)
	assert.Equal(t, "tool", messages[0].Role)
	assert.Equal(t, "call_123", messages[0].ToolCallID)
	assert.Equal(t, &CacheControl{Type: "ephemeral", TTL: "1h"}, messages[0].Content[0].CacheControl)
}

func TestMessagesFromLLMWithOptions_CacheControlPromptHintsOnToolResultsWithSecondaryContent(t *testing.T) {
	messages := MessagesFromLLMWithOptions(llms.Message{
		Role:       "tool",
		ToolCallID: "call_123",
		Content: content.Content{
			&content.JSON{Data: json.RawMessage(`{"status":"done"}`)},
			&content.CacheHint{Duration: "short"},
			&content.Text{Text: "Process finished."},
			&content.CacheHint{Duration: "long"},
		},
	}, chatMessageEncodingOptions{cacheControlPromptHints: true})

	require.Len(t, messages, 2)

	require.Len(t, messages[0].Content, 1)
	assert.Equal(t, "tool", messages[0].Role)
	assert.Equal(t, "call_123", messages[0].ToolCallID)
	assert.Equal(t, &CacheControl{Type: "ephemeral"}, messages[0].Content[0].CacheControl)

	require.Len(t, messages[1].Content, 1)
	assert.Equal(t, "user", messages[1].Role)
	assert.Equal(t, &CacheControl{Type: "ephemeral", TTL: "1h"}, messages[1].Content[0].CacheControl)
}

func TestToolCallDeltaToLLMPreservesMetadata(t *testing.T) {
	input := toolCallDelta{
		ID:   "call_custom",
		Type: "custom",
		Custom: &customToolCall{
			Name:  "custom_tool",
			Input: ptr("payload"),
		},
	}
	llmCall, err := input.ToLLM()
	require.NoError(t, err)
	require.Equal(t, "custom_tool", llmCall.Name)
	require.Equal(t, "payload", string(llmCall.Arguments))
	require.Equal(t, "custom", llmCall.Metadata["openai:item_type"])

	functionDelta := toolCallDelta{
		ID: "call_function",
		Function: &toolCallFunction{
			Name:      "lookup",
			Arguments: `{"query":"value"}`,
		},
	}
	llmFunctionCall, err := functionDelta.ToLLM()
	require.NoError(t, err)
	require.Equal(t, "lookup", llmFunctionCall.Name)
	require.Equal(t, `{"query":"value"}`, string(llmFunctionCall.Arguments))
	require.Equal(t, "function", llmFunctionCall.Metadata["openai:item_type"])

	malformed := toolCallDelta{ID: "call_bad"}
	_, err = malformed.ToLLM()
	require.Error(t, err)
	require.Contains(t, err.Error(), "malformed tool call delta")
}

func TestChatCompletions_ToolChoice_Mapping(t *testing.T) {
	// Build toolbox with two function tools
	weatherSchema := tools.FunctionSchema{Name: "get_weather", Description: "Weather", Parameters: tools.ValueSchema{Type: "object"}}
	timeSchema := tools.FunctionSchema{Name: "get_time", Description: "Time", Parameters: tools.ValueSchema{Type: "object"}}
	tb := tools.Box(
		tools.External("Weather", &weatherSchema, func(r tools.Runner, params json.RawMessage) tools.Result { return tools.SuccessFromString("ok") }),
		tools.External("Time", &timeSchema, func(r tools.Runner, params json.RawMessage) tools.Result { return tools.SuccessFromString("ok") }),
	)

	// Start test server to capture payloads
	payloadCh := make(chan map[string]any, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var m map[string]any
		_ = json.NewDecoder(r.Body).Decode(&m)
		payloadCh <- m
		w.Header().Set("Content-Type", "text/event-stream")
		// minimal SSE stream
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{}}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer ts.Close()

	t.Run("AllowOnly->allowed_tools auto", func(t *testing.T) {
		tb.Choice = tools.AllowOnly("get_weather")
		m := NewChatCompletionsAPI("", "gpt-4o")
		m.WithEndpoint(ts.URL, "Test")
		// Fire request
		stream := m.Generate(context.Background(), nil, nil, tb, nil)
		require.NoError(t, stream.Err())
		payload := <-payloadCh
		// tools present
		require.NotNil(t, payload["tools"])
		// tool_choice should be allowed_tools with mode auto
		tc := payload["tool_choice"].(map[string]any)
		assert.Equal(t, "allowed_tools", tc["type"])
		assert.Equal(t, "auto", tc["mode"])
		toolsList := tc["tools"].([]any)
		require.GreaterOrEqual(t, len(toolsList), 1)
		first := toolsList[0].(map[string]any)
		assert.Equal(t, "function", first["type"])
		fn := first["function"].(map[string]any)
		assert.Equal(t, "get_weather", fn["name"])
	})

	t.Run("RequireOneOf single -> force function", func(t *testing.T) {
		tb.Choice = tools.RequireOneOf("get_time")
		m := NewChatCompletionsAPI("", "gpt-4o")
		m.WithEndpoint(ts.URL, "Test")
		_ = m.Generate(context.Background(), nil, nil, tb, nil)
		payload := <-payloadCh
		tc := payload["tool_choice"].(map[string]any)
		assert.Equal(t, "function", tc["type"])
		fn := tc["function"].(map[string]any)
		assert.Equal(t, "get_time", fn["name"])
	})

	t.Run("RequireOneOf multiple -> allowed_tools required", func(t *testing.T) {
		tb.Choice = tools.RequireOneOf("get_weather", "get_time")
		m := NewChatCompletionsAPI("", "gpt-4o")
		m.WithEndpoint(ts.URL, "Test")
		_ = m.Generate(context.Background(), nil, nil, tb, nil)
		payload := <-payloadCh
		tc := payload["tool_choice"].(map[string]any)
		assert.Equal(t, "allowed_tools", tc["type"])
		assert.Equal(t, "required", tc["mode"])
		toolsList := tc["tools"].([]any)
		require.Len(t, toolsList, 2)
	})
}

func TestBuildPayload_DefaultPromptCacheRetention(t *testing.T) {
	m := NewChatCompletionsAPI("", "gpt-5")
	payload, err := m.BuildPayload(
		content.Content{
			&content.Text{Text: "Cache this"},
			&content.CacheHint{Duration: "long"},
		},
		nil,
		nil,
		nil,
	)
	require.NoError(t, err)
	require.Equal(t, "24h", payload["prompt_cache_retention"])
}

func TestBuildPayload_EncodesVideoURLContent(t *testing.T) {
	m := NewChatCompletionsAPI("", "gpt-4o")
	payload, err := m.BuildPayload(
		nil,
		[]llms.Message{{
			Role: "user",
			Content: content.Content{
				&content.Text{Text: "Describe this video."},
				&content.VideoURL{URL: "https://example.com/clip.mp4", MimeType: "video/mp4"},
			},
		}},
		nil,
		nil,
	)
	require.NoError(t, err)

	encoded, err := json.Marshal(payload)
	require.NoError(t, err)

	var raw map[string]any
	require.NoError(t, json.Unmarshal(encoded, &raw))

	messages, ok := raw["messages"].([]any)
	require.True(t, ok)
	require.Len(t, messages, 1)

	message := messages[0].(map[string]any)
	messageContent := message["content"].([]any)
	require.Len(t, messageContent, 2)

	videoPart := messageContent[1].(map[string]any)
	assert.Equal(t, "video_url", videoPart["type"])
	assert.Equal(t, map[string]any{"url": "https://example.com/clip.mp4"}, videoPart["video_url"])
}

// A document goes in a "file" part, which OpenAI and OpenRouter read a PDF
// from; an image part with a PDF in it is refused. OpenAI refuses a file part
// without a filename, so a document that names none is named for its type.
func TestBuildPayload_EncodesDocumentURLContent(t *testing.T) {
	m := NewChatCompletionsAPI("", "gpt-4o")
	payload, err := m.BuildPayload(
		nil,
		[]llms.Message{{
			Role: "user",
			Content: content.Content{
				&content.DocumentURL{URL: "data:application/pdf;base64,JVBERi0=", Filename: "menu.pdf"},
				&content.DocumentURL{URL: "data:application/pdf;base64,JVBERi0="},
			},
		}},
		nil,
		nil,
	)
	require.NoError(t, err)

	encoded, err := json.Marshal(payload)
	require.NoError(t, err)

	var raw map[string]any
	require.NoError(t, json.Unmarshal(encoded, &raw))
	messageContent := raw["messages"].([]any)[0].(map[string]any)["content"].([]any)
	require.Len(t, messageContent, 2)

	assert.Equal(t, map[string]any{
		"type": "file",
		"file": map[string]any{"filename": "menu.pdf", "file_data": "data:application/pdf;base64,JVBERi0="},
	}, messageContent[0])
	assert.Equal(t, map[string]any{
		"type": "file",
		"file": map[string]any{"filename": "document.pdf", "file_data": "data:application/pdf;base64,JVBERi0="},
	}, messageContent[1])
}

func TestBuildPayload_EncodesAudioURLContent(t *testing.T) {
	m := NewChatCompletionsAPI("", "gpt-4o-audio-preview")
	payload, err := m.BuildPayload(
		nil,
		[]llms.Message{{
			Role: "user",
			Content: content.Content{
				&content.Text{Text: "Transcribe this audio."},
				&content.AudioURL{URL: "data:audio/wav;base64,YXVkaW8tYnl0ZXM="},
			},
		}},
		nil,
		nil,
	)
	require.NoError(t, err)

	encoded, err := json.Marshal(payload)
	require.NoError(t, err)

	var raw map[string]any
	require.NoError(t, json.Unmarshal(encoded, &raw))

	messages, ok := raw["messages"].([]any)
	require.True(t, ok)
	require.Len(t, messages, 1)

	message := messages[0].(map[string]any)
	messageContent := message["content"].([]any)
	require.Len(t, messageContent, 2)

	audioPart := messageContent[1].(map[string]any)
	assert.Equal(t, "input_audio", audioPart["type"])
	assert.Equal(t, map[string]any{"data": "YXVkaW8tYnl0ZXM=", "format": "wav"}, audioPart["input_audio"])
}

func TestBuildPayloadWithContext_EncodesRemoteAudioURLContent(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/clip.mp3" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		_, _ = w.Write([]byte("remote-audio"))
	}))
	defer ts.Close()

	m := NewChatCompletionsAPI("", "gpt-4o-audio-preview")
	payload, err := m.BuildPayloadWithContext(
		context.Background(),
		nil,
		[]llms.Message{{
			Role: "user",
			Content: content.Content{
				&content.Text{Text: "Transcribe this audio."},
				&content.AudioURL{URL: ts.URL + "/clip.mp3"},
			},
		}},
		nil,
		nil,
	)
	require.NoError(t, err)

	encoded, err := json.Marshal(payload)
	require.NoError(t, err)

	var raw map[string]any
	require.NoError(t, json.Unmarshal(encoded, &raw))

	messages, ok := raw["messages"].([]any)
	require.True(t, ok)
	require.Len(t, messages, 1)

	message := messages[0].(map[string]any)
	messageContent := message["content"].([]any)
	require.Len(t, messageContent, 2)

	audioPart := messageContent[1].(map[string]any)
	assert.Equal(t, "input_audio", audioPart["type"])
	assert.Equal(t, map[string]any{"data": base64.StdEncoding.EncodeToString([]byte("remote-audio")), "format": "mp3"}, audioPart["input_audio"])
}

func TestGenerate_EncodesRemoteAudioURLBeforeRequest(t *testing.T) {
	payloadCh := make(chan map[string]any, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/clip.wav":
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write([]byte("remote-audio"))
		case "/chat":
			defer r.Body.Close()
			var payload map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
			payloadCh <- payload
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{}}]}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	m := NewChatCompletionsAPI("", "gpt-4o-audio-preview").
		WithEndpoint(ts.URL+"/chat", "Test")

	stream := m.Generate(context.Background(), nil, []llms.Message{{
		Role: "user",
		Content: content.Content{
			&content.Text{Text: "Transcribe this audio."},
			&content.AudioURL{URL: ts.URL + "/clip.wav"},
		},
	}}, nil, nil)
	require.NoError(t, stream.Err())
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	payload := <-payloadCh
	messages, ok := payload["messages"].([]any)
	require.True(t, ok)
	require.Len(t, messages, 1)

	message := messages[0].(map[string]any)
	messageContent := message["content"].([]any)
	require.Len(t, messageContent, 2)

	audioPart := messageContent[1].(map[string]any)
	assert.Equal(t, "input_audio", audioPart["type"])
	assert.Equal(t, map[string]any{"data": base64.StdEncoding.EncodeToString([]byte("remote-audio")), "format": "wav"}, audioPart["input_audio"])
}

func TestBuildPayload_DefaultPromptCacheRetention_NotSentToCustomEndpoint(t *testing.T) {
	m := NewChatCompletionsAPI("", "gpt-5").
		WithEndpoint("https://api.groq.com/openai/v1/chat/completions", "Groq")
	payload, err := m.BuildPayload(
		content.Content{
			&content.Text{Text: "Cache this"},
			&content.CacheHint{Duration: "long"},
		},
		nil,
		nil,
		nil,
	)
	require.NoError(t, err)
	_, ok := payload["prompt_cache_retention"]
	assert.False(t, ok)
}

func TestBuildPayload_WithPromptCacheRetention_SentToCustomEndpointWhenExplicit(t *testing.T) {
	m := NewChatCompletionsAPI("", "gpt-5").
		WithEndpoint("https://api.groq.com/openai/v1/chat/completions", "Groq").
		WithPromptCacheRetention("24h")
	payload, err := m.BuildPayload(
		content.Content{
			&content.Text{Text: "Cache this"},
			&content.CacheHint{Duration: "long"},
		},
		nil,
		nil,
		nil,
	)
	require.NoError(t, err)
	require.Equal(t, "24h", payload["prompt_cache_retention"])
}

func TestChatCompletionsStream_ReasoningDetailsDeltaAndAggregate(t *testing.T) {
	// A URL-safe base64 token, the shape OpenAI's Responses reasoning blobs take
	// when OpenRouter relays them: it is not decodable as standard base64, and it
	// must reach the next request byte for byte.
	const encrypted = "gAAAAABqccT0GkPaBas6YYMfXhseiAeD64kXBk_j5VUy2r2InH9o7tzAzuFF-Q=="
	sse := strings.Join([]string{
		`data: {"id":"chat_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","id":"r1","text":"Hello ","format":"anthropic-claude-v1","index":0}]}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","id":"r1","signature":"sig-1","format":"anthropic-claude-v1","index":0}]}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","id":"r2","data":"` + encrypted + `","signature":"enc-sig","format":"anthropic-claude-v1","index":1}]}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"content":"Done"}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}

	var thoughts []content.Thought
	var thinkingDone int
	for status := range stream.Iter() {
		switch status {
		case llms.StreamStatusThinking:
			thoughts = append(thoughts, stream.Thought())
		case llms.StreamStatusThinkingDone:
			thinkingDone++
		}
	}
	require.NoError(t, stream.Err())
	require.Len(t, thoughts, 3)

	assert.Equal(t, "r1", thoughts[0].ID)
	assert.Equal(t, "Hello ", thoughts[0].Text)
	assert.Equal(t, "anthropic-claude-v1", thoughts[0].Metadata["openai:reasoning_format"])
	assert.Equal(t, "0", thoughts[0].Metadata["openai:reasoning_index"])

	assert.Equal(t, "r1", thoughts[1].ID)
	assert.Empty(t, thoughts[1].Text)
	assert.Equal(t, "sig-1", thoughts[1].Signature)
	assert.Equal(t, "0", thoughts[1].Metadata["openai:reasoning_index"])

	assert.Equal(t, "r2", thoughts[2].ID)
	assert.Equal(t, "(Redacted)", thoughts[2].Text)
	assert.Equal(t, encrypted, thoughts[2].Encrypted)
	assert.Equal(t, "enc-sig", thoughts[2].Signature)
	assert.True(t, thoughts[2].Summary)
	assert.Equal(t, "1", thoughts[2].Metadata["openai:reasoning_index"])

	assert.Equal(t, 1, thinkingDone)
	assert.Equal(t, "Done", stream.Text())

	msg := stream.Message()
	require.Len(t, msg.Content, 3)

	firstThought, ok := msg.Content[0].(*content.Thought)
	require.True(t, ok)
	assert.Equal(t, "r1", firstThought.ID)
	assert.Equal(t, "Hello ", firstThought.Text)
	assert.Equal(t, "sig-1", firstThought.Signature)
	assert.Equal(t, "anthropic-claude-v1", firstThought.Metadata["openai:reasoning_format"])
	assert.Equal(t, "0", firstThought.Metadata["openai:reasoning_index"])

	secondThought, ok := msg.Content[1].(*content.Thought)
	require.True(t, ok)
	assert.Equal(t, "r2", secondThought.ID)
	assert.Equal(t, "(Redacted)", secondThought.Text)
	assert.Equal(t, encrypted, secondThought.Encrypted)
	assert.Equal(t, "enc-sig", secondThought.Signature)
	assert.True(t, secondThought.Summary)
	assert.Equal(t, "1", secondThought.Metadata["openai:reasoning_index"])

	text, ok := msg.Content[2].(*content.Text)
	require.True(t, ok)
	assert.Equal(t, "Done", text.Text)
}

func TestChatCompletionsStream_ReasoningSummaryDeltaAndAggregate(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"chat_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.summary","id":"rs1","summary":"Summarized reasoning","format":"anthropic-claude-v1","index":0}]}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}

	var thoughts []content.Thought
	for status := range stream.Iter() {
		if status == llms.StreamStatusThinking {
			thoughts = append(thoughts, stream.Thought())
		}
	}
	require.NoError(t, stream.Err())
	require.Len(t, thoughts, 1)
	assert.Equal(t, "rs1", thoughts[0].ID)
	assert.Equal(t, "Summarized reasoning", thoughts[0].Text)
	assert.True(t, thoughts[0].Summary)
	assert.Equal(t, "0", thoughts[0].Metadata["openai:reasoning_index"])

	msg := stream.Message()
	require.Len(t, msg.Content, 1)
	summary, ok := msg.Content[0].(*content.Thought)
	require.True(t, ok)
	assert.Equal(t, "rs1", summary.ID)
	assert.Equal(t, "Summarized reasoning", summary.Text)
	assert.True(t, summary.Summary)
	assert.Equal(t, "anthropic-claude-v1", summary.Metadata["openai:reasoning_format"])
}

func TestChatCompletionsStream_ApplyReasoningDetail_DoesNotMatchDifferentIDByIndex(t *testing.T) {
	stream := &ChatCompletionsStream{
		message: llms.Message{
			Content: content.Content{
				&content.Thought{
					ID:       "r1",
					Text:     "existing",
					Metadata: map[string]string{"openai:reasoning_index": "0"},
				},
			},
		},
	}

	thought := stream.applyReasoningDetail(ReasoningDetail{
		Type:  "reasoning.text",
		ID:    "r2",
		Index: intPtr(0),
		Text:  "new",
	})
	require.NotNil(t, thought)
	assert.Equal(t, "r2", thought.ID)
	assert.Equal(t, "new", thought.Text)

	require.Len(t, stream.message.Content, 2)

	firstThought, ok := stream.message.Content[0].(*content.Thought)
	require.True(t, ok)
	assert.Equal(t, "r1", firstThought.ID)
	assert.Equal(t, "existing", firstThought.Text)

	secondThought, ok := stream.message.Content[1].(*content.Thought)
	require.True(t, ok)
	assert.Equal(t, "r2", secondThought.ID)
	assert.Equal(t, "new", secondThought.Text)
	assert.Equal(t, "0", secondThought.Metadata["openai:reasoning_index"])
}

func TestBuildPayload_WithCacheControlPromptHintsAndAssistantReasoningReplay(t *testing.T) {
	m := NewChatCompletionsAPI("", "test-model").
		WithCacheControlPromptHints().
		WithAssistantReasoningReplay()

	payload, err := m.BuildPayload(
		content.Content{
			&content.Text{Text: "Cache me"},
			&content.CacheHint{Duration: "long"},
		},
		[]llms.Message{{
			Role: "assistant",
			Content: content.Content{
				&content.Thought{
					ID:       "t1",
					Text:     "first",
					Metadata: map[string]string{"openai:reasoning_format": "anthropic-claude-v1", "openai:reasoning_index": "0"},
				},
				&content.Thought{
					ID:        "t2",
					Text:      "(Redacted)",
					Encrypted: "gAAAAABopaque-token_-",
					Summary:   true,
					Metadata:  map[string]string{"openai:reasoning_index": "1"},
				},
			},
		}},
		nil,
		nil,
	)
	require.NoError(t, err)

	encoded, err := json.Marshal(payload)
	require.NoError(t, err)

	var raw map[string]any
	require.NoError(t, json.Unmarshal(encoded, &raw))

	_, hasPromptCacheRetention := raw["prompt_cache_retention"]
	assert.False(t, hasPromptCacheRetention)

	messages := raw["messages"].([]any)
	require.Len(t, messages, 2)

	system := messages[0].(map[string]any)
	systemContent := system["content"].([]any)
	firstPart := systemContent[0].(map[string]any)
	assert.Equal(t, map[string]any{"type": "ephemeral", "ttl": "1h"}, firstPart["cache_control"])

	assistant := messages[1].(map[string]any)
	reasoningDetails := assistant["reasoning_details"].([]any)
	require.Len(t, reasoningDetails, 2)
	assert.Equal(t, "reasoning.text", reasoningDetails[0].(map[string]any)["type"])
	assert.Equal(t, "reasoning.encrypted", reasoningDetails[1].(map[string]any)["type"])
}

func TestBuildPayload_AssistantReasoningReplayWithoutVisibleContent(t *testing.T) {
	m := NewChatCompletionsAPI("", "test-model").WithAssistantReasoningReplay()

	payload, err := m.BuildPayload(nil, []llms.Message{{
		Role: "assistant",
		Content: content.Content{
			&content.Thought{ID: "r1", Text: "thinking"},
		},
	}}, nil, nil)
	require.NoError(t, err)

	messages := payload["messages"].([]Message)
	require.Len(t, messages, 1)
	assert.Empty(t, messages[0].Content)
	require.Len(t, messages[0].ReasoningDetails, 1)
	assert.Equal(t, "r1", messages[0].ReasoningDetails[0].ID)
	assert.Equal(t, "thinking", messages[0].ReasoningDetails[0].Text)
}

func TestDoRequest_WithHeader(t *testing.T) {
	var gotHeader string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotHeader = r.Header.Get("HTTP-Referer")
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{}}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer ts.Close()

	m := NewChatCompletionsAPI("", "test-model").
		WithEndpoint(ts.URL, "Test").
		WithHeader("HTTP-Referer", "https://example.com")

	stream := m.DoRequest(context.Background(), map[string]any{
		"model":    "test-model",
		"messages": []Message{},
		"stream":   true,
	})
	require.NoError(t, stream.Err())
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())
	assert.Equal(t, "https://example.com", gotHeader)
}

func TestDoRequest_OpenRouterErrorMetadata(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{
			"error": {
				"code": 400,
				"message": "Provider returned error",
				"type": "invalid_request_error",
				"metadata": {
					"provider_name": "Anthropic",
					"raw": "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: 250000 tokens > 200000 maximum\"}}"
				}
			}
		}`))
	}))
	defer ts.Close()

	stream := New("", "test-model").WithEndpoint(ts.URL, "OpenRouter").DoRequest(context.Background(), map[string]any{
		"model":    "test-model",
		"messages": []Message{},
		"stream":   true,
	})

	var httpErr *llms.HTTPError
	require.ErrorAs(t, stream.Err(), &httpErr)
	assert.Equal(t, http.StatusBadRequest, httpErr.StatusCode)
	assert.Equal(t, "400", httpErr.ErrorCode)
	assert.Equal(t, "invalid_request_error", httpErr.ErrorType)
	assert.Equal(t, "Provider returned error", httpErr.Message)
	assert.Equal(t, "Anthropic", httpErr.Metadata.ProviderName)
	assert.Equal(t, json.RawMessage(`{"error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"}}`), httpErr.Metadata.Raw)
	assert.Equal(t, "invalid_request_error", httpErr.Metadata.RawErrorType)
	assert.Equal(t, "prompt is too long: 250000 tokens > 200000 maximum", httpErr.Metadata.RawErrorMessage)
}

// TestChatCompletionsStream_EncryptedReasoningReplaysVerbatim covers the full
// round trip for an OpenAI Responses reasoning blob relayed by OpenRouter: the
// token arrives as URL-safe base64 (a Fernet token, which standard base64 cannot
// decode), and the assistant replay has to hand the exact same string back so the
// upstream can decrypt it.
func TestChatCompletionsStream_EncryptedReasoningReplaysVerbatim(t *testing.T) {
	const token = "gAAAAABqccT0GkPaBas6YYMfXhseiAeD64kXBk_j5VUy2r2InH9o7tzAzuFF-Q=="
	_, err := base64.StdEncoding.DecodeString(token)
	require.Error(t, err, "fixture must not be decodable as standard base64")

	sse := strings.Join([]string{
		`data: {"id":"chat_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","id":"rs_1","data":"` + token + `","format":"openai-responses-v1","index":0}]}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"content":"42"}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	replayed, err := NewChatCompletionsAPI("", "test-model").
		WithAssistantReasoningReplay().
		BuildPayload(nil, []llms.Message{stream.Message()}, nil, nil)
	require.NoError(t, err)

	messages := replayed["messages"].([]Message)
	require.Len(t, messages, 1)
	require.Len(t, messages[0].ReasoningDetails, 1)
	detail := messages[0].ReasoningDetails[0]
	assert.Equal(t, "reasoning.encrypted", detail.Type)
	assert.Equal(t, token, detail.Data)
	assert.Equal(t, "openai-responses-v1", detail.Format)
}

// TestChatCompletionsStream_LegacyReasoningFieldDeduped covers OpenRouter's habit
// of sending the same reasoning twice per chunk: once in the legacy "reasoning"
// string and once as a structured reasoning_details entry. Only the structured
// form may reach the message, or the thinking text is doubled on screen and the
// replayed assistant message grows an extra reasoning.text detail.
func TestChatCompletionsStream_LegacyReasoningFieldDeduped(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"chat_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning":"Solving ","reasoning_details":[{"type":"reasoning.summary","summary":"Solving ","format":"openai-responses-v1","index":0}]}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning":"it.","reasoning_details":[{"type":"reasoning.summary","summary":"it.","format":"openai-responses-v1","index":0}]}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"content":"42"}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	msg := stream.Message()
	require.Len(t, msg.Content, 2)
	thought, ok := msg.Content[0].(*content.Thought)
	require.True(t, ok)
	assert.Equal(t, "Solving it.", thought.Text)

	replayed, err := NewChatCompletionsAPI("", "test-model").
		WithAssistantReasoningReplay().
		BuildPayload(nil, []llms.Message{msg}, nil, nil)
	require.NoError(t, err)
	messages := replayed["messages"].([]Message)
	require.Len(t, messages[0].ReasoningDetails, 1)
	assert.Equal(t, "reasoning.summary", messages[0].ReasoningDetails[0].Type)
	assert.Equal(t, "Solving it.", messages[0].ReasoningDetails[0].Summary)
}

// TestChatCompletionsStream_LegacyReasoningFieldAloneStillStreams keeps the
// legacy path alive for providers that only send the plain "reasoning" string.
func TestChatCompletionsStream_LegacyReasoningFieldAloneStillStreams(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"chat_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"reasoning":"Thinking hard."}}]}`,
		`data: {"id":"chat_1","choices":[{"delta":{"content":"42"}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	var thoughts []content.Thought
	for status := range stream.Iter() {
		if status == llms.StreamStatusThinking {
			thoughts = append(thoughts, stream.Thought())
		}
	}
	require.NoError(t, stream.Err())
	require.Len(t, thoughts, 1)
	assert.Equal(t, "Thinking hard.", thoughts[0].Text)
}

func intPtr(v int) *int {
	return &v
}

func TestBuildPayload_ServerToolsAppendedAfterFunctionTools(t *testing.T) {
	weatherSchema := tools.FunctionSchema{Name: "get_weather", Description: "Weather", Parameters: tools.ValueSchema{Type: "object"}}
	tb := tools.Box(
		tools.External("Weather", &weatherSchema, func(r tools.Runner, params json.RawMessage) tools.Result { return tools.SuccessFromString("ok") }),
	)
	webSearch := map[string]any{"type": "openrouter:web_search", "parameters": map[string]any{"engine": "exa"}}

	m := NewChatCompletionsAPI("", "gpt-5").WithServerTools(webSearch)
	payload, err := m.BuildPayload(content.FromText("hi"), nil, tb, nil)
	require.NoError(t, err)

	// Round-trip through JSON so both function and server tools compare in map form.
	raw, err := json.Marshal(payload["tools"])
	require.NoError(t, err)
	var entries []map[string]any
	require.NoError(t, json.Unmarshal(raw, &entries))
	require.Len(t, entries, 2)
	require.Equal(t, "function", entries[0]["type"])
	require.Equal(t, "openrouter:web_search", entries[1]["type"])
}

func TestBuildPayload_ServerToolsWithoutToolbox(t *testing.T) {
	webSearch := map[string]any{"type": "openrouter:web_search"}

	m := NewChatCompletionsAPI("", "gpt-5").WithServerTools(webSearch)
	payload, err := m.BuildPayload(content.FromText("hi"), nil, nil, nil)
	require.NoError(t, err)

	require.Equal(t, []any{webSearch}, payload["tools"])
	_, hasChoice := payload["tool_choice"]
	require.False(t, hasChoice)
}

func TestChatCompletionsStream_SearchAnnotationsAggregate(t *testing.T) {
	// OpenRouter streams provider-executed search citations one url_citation
	// per chunk, with duplicates possible across searches. The stream emits one
	// aggregated search activity at the end with URL-deduplicated sources.
	sse := strings.Join([]string{
		`data: {"id":"gen_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"annotations":[{"type":"url_citation","url_citation":{"url":"https://nodejs.org/en","title":"Node.js"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"annotations":[{"type":"url_citation","url_citation":{"url":"https://endoflife.date/nodejs","title":"endoflife"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"annotations":[{"type":"url_citation","url_citation":{"url":"https://nodejs.org/en","title":"Node.js"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"content":"Answer"}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}

	var searches []llms.SearchActivity
	var sawTextBeforeSearch bool
	for status := range stream.Iter() {
		switch status {
		case llms.StreamStatusText:
			sawTextBeforeSearch = len(searches) == 0
		case llms.StreamStatusSearch:
			searches = append(searches, stream.Search())
		}
	}
	require.NoError(t, stream.Err())
	require.Len(t, searches, 1)
	assert.True(t, sawTextBeforeSearch, "search activity must aggregate at stream end, after content")
	assert.Equal(t, "web", searches[0].Source)
	assert.Equal(t, 2, searches[0].ResultCount)
	assert.Equal(t, []llms.SearchSource{
		{Title: "Node.js", URL: "https://nodejs.org/en"},
		{Title: "endoflife", URL: "https://endoflife.date/nodejs"},
	}, searches[0].Sources)
}

func TestChatCompletionsStream_ToolCallIndexOffsetByServerTool(t *testing.T) {
	// A provider-executed tool (e.g. openrouter:web_search) occupies a stream
	// index without ever appearing as a tool_calls delta, so the first function
	// call of the message arrives at index 1. Captured live from OpenRouter
	// (openai/gpt-5.6-terra with openrouter:web_search + one function tool).
	sse := strings.Join([]string{
		`data: {"id":"gen_1","choices":[{"delta":{"role":"assistant","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com","title":"Example"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_1","type":"function","function":{"name":"save_colors","arguments":""}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{\"hex\":"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"#AC2318\"}"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}

	var statuses []llms.StreamStatus
	for status := range stream.Iter() {
		statuses = append(statuses, status)
	}
	require.NoError(t, stream.Err())
	assert.Equal(t, []llms.StreamStatus{
		llms.StreamStatusMessageStart,
		llms.StreamStatusToolCallBegin,
		llms.StreamStatusToolCallDelta,
		llms.StreamStatusToolCallDelta,
		llms.StreamStatusToolCallReady,
		llms.StreamStatusSearch,
	}, statuses)
	require.Len(t, stream.Message().ToolCalls, 1)
	toolCall := stream.Message().ToolCalls[0]
	assert.Equal(t, "call_1", toolCall.ID)
	assert.Equal(t, "save_colors", toolCall.Name)
	assert.JSONEq(t, `{"hex":"#AC2318"}`, string(toolCall.Arguments))
}

func TestChatCompletionsStream_SparseToolCallIndexesKeepDistinctCalls(t *testing.T) {
	// Two function calls at non-contiguous stream indices (a server tool sits
	// between them at index 1) must stay distinct calls with their own
	// argument buffers.
	sse := strings.Join([]string{
		`data: {"id":"gen_1","choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"first","arguments":"{}"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"tool_calls":[{"index":2,"id":"call_b","type":"function","function":{"name":"second","arguments":""}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"tool_calls":[{"index":2,"function":{"arguments":"{\"x\":1}"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())
	require.Len(t, stream.Message().ToolCalls, 2)
	assert.Equal(t, "first", stream.Message().ToolCalls[0].Name)
	assert.JSONEq(t, `{}`, string(stream.Message().ToolCalls[0].Arguments))
	assert.Equal(t, "second", stream.Message().ToolCalls[1].Name)
	assert.JSONEq(t, `{"x":1}`, string(stream.Message().ToolCalls[1].Arguments))
}

func TestChatCompletionsStream_NoSearchWithoutAnnotations(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"gen_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"content":"Answer"}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	for status := range stream.Iter() {
		require.NotEqual(t, llms.StreamStatusSearch, status)
	}
	require.NoError(t, stream.Err())
}

func TestChatCompletionsStream_ConsumerStopDuringDeferredThinkingDone(t *testing.T) {
	// Abnormal EOF while thinking, with citations collected: if the consumer
	// stops on the deferred ThinkingDone, the deferred search emission must not
	// call the already-finished yield (that would panic the process).
	sse := strings.Join([]string{
		`data: {"id":"gen_1","choices":[{"delta":{"role":"assistant"}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com","title":"Example"}}]}}]}`,
		`data: {"id":"gen_1","choices":[{"delta":{"reasoning":"thinking..."}}]}`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	for status := range stream.Iter() {
		if status == llms.StreamStatusThinkingDone {
			break
		}
	}
}

// A mid-stream error arrives after the gateway already committed HTTP 200, as a
// chat.completion.chunk with a top-level "error" object and finish_reason
// "error" (OpenRouter's documented wire shape). It must surface through Err()
// as an HTTPError — before this was parsed, the event was silently dropped and
// the stream looked like a clean empty response.
func TestChatCompletionsStream_MidStreamErrorEvent(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"gen-1","object":"chat.completion.chunk","created":1790970000,"model":"anthropic/claude-opus-5.5","provider":"Claude Platform on AWS","error":{"code":413,"message":"Provider returned error","metadata":{"error_type":"payload_too_large","provider_code":"request_too_large"}},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}

	var httpErr *llms.HTTPError
	require.ErrorAs(t, stream.Err(), &httpErr)
	assert.Equal(t, 413, httpErr.StatusCode)
	assert.Equal(t, "413", httpErr.ErrorCode)
	assert.Equal(t, "payload_too_large", httpErr.ErrorType)
	assert.Equal(t, "Provider returned error", httpErr.Message)
	// metadata.provider_code is the upstream provider's own code.
	assert.Equal(t, "request_too_large", httpErr.Metadata.RawErrorCode)
	// provider_name falls back to the chunk's top-level "provider" field.
	assert.Equal(t, "Claude Platform on AWS", httpErr.Metadata.ProviderName)
	assert.True(t, httpErr.IsRequestTooLarge())
}

func TestChatCompletionsStream_MidStreamContextLengthError(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"gen-1","object":"chat.completion.chunk","created":1790970000,"model":"anthropic/claude-opus-5.5","provider":"Claude Platform on AWS","error":{"code":400,"message":"Provider returned error","metadata":{"error_type":"context_length_exceeded","provider_name":"Claude Platform on AWS","raw":"{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: 1203058 tokens > 1000000 maximum\"}}"}},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	for range stream.Iter() {
	}

	var httpErr *llms.HTTPError
	require.ErrorAs(t, stream.Err(), &httpErr)
	assert.Equal(t, 400, httpErr.StatusCode)
	assert.Equal(t, "context_length_exceeded", httpErr.ErrorType)
	assert.Equal(t, "Claude Platform on AWS", httpErr.Metadata.ProviderName)
	assert.Equal(t, "invalid_request_error", httpErr.Metadata.RawErrorType)
	assert.Equal(t, "prompt is too long: 1203058 tokens > 1000000 maximum", httpErr.Metadata.RawErrorMessage)
	assert.True(t, httpErr.IsRequestTooLarge())
}

func TestChatCompletionsStream_MidStreamErrorAfterContent(t *testing.T) {
	// The failure can land after real output; the content stays on Message()
	// while Err() reports the provider error instead of looking like a clean
	// completion.
	sse := strings.Join([]string{
		`data: {"id":"gen-1","object":"chat.completion.chunk","created":1790970000,"model":"test-model","provider":"TestProvider","choices":[{"index":0,"delta":{"role":"assistant","content":"partial answer"}}]}`,
		`data: {"id":"gen-1","object":"chat.completion.chunk","created":1790970000,"model":"test-model","provider":"TestProvider","error":{"code":502,"message":"Provider disconnected mid-stream","metadata":{"error_type":"provider_unavailable"}},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	var sawText bool
	for status := range stream.Iter() {
		if status == llms.StreamStatusText {
			sawText = true
		}
	}
	assert.True(t, sawText)
	assert.Equal(t, "partial answer", stream.Text())

	var httpErr *llms.HTTPError
	require.ErrorAs(t, stream.Err(), &httpErr)
	assert.Equal(t, 502, httpErr.StatusCode)
	assert.Equal(t, "provider_unavailable", httpErr.ErrorType)
	assert.False(t, httpErr.IsRequestTooLarge())
}

func TestChatCompletionsStream_MidStreamErrorClosesThinking(t *testing.T) {
	// A thinking block left open by the error gets its ThinkingDone before the
	// stream ends, the same as [DONE] would emit.
	sse := strings.Join([]string{
		`data: {"id":"gen-1","choices":[{"delta":{"role":"assistant","reasoning":"thinking..."}}]}`,
		`data: {"id":"gen-1","provider":"TestProvider","error":{"code":504,"message":"Provider timeout","metadata":{"error_type":"timeout"}},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}`,
		`data: [DONE]`,
		"",
	}, "\n")

	stream := &ChatCompletionsStream{ctx: context.Background(), model: "test", stream: strings.NewReader(sse)}
	var sawThinkingDone bool
	for status := range stream.Iter() {
		if status == llms.StreamStatusThinkingDone {
			sawThinkingDone = true
		}
	}
	assert.True(t, sawThinkingDone)
	var httpErr *llms.HTTPError
	require.ErrorAs(t, stream.Err(), &httpErr)
	assert.Equal(t, 504, httpErr.StatusCode)
}

func TestBuildPayloadGroupsParallelToolResultsBeforeAttachments(t *testing.T) {
	batch := []llms.Message{
		{Role: "assistant", ToolCalls: []llms.ToolCall{
			{ID: "a", Name: "captureScreenshot"},
			{ID: "b", Name: "queryElements"},
			{ID: "c", Name: "listModules"},
		}},
		{Role: "tool", ToolCallID: "a", Content: content.FromTextAndImage("screenshot", "https://example.com/screenshot.png")},
		{Role: "tool", ToolCallID: "b", Content: content.Content{&content.Text{Text: "elements"}, &content.Text{Text: "element details"}}},
		{Role: "tool", ToolCallID: "c", Content: content.FromText("modules")},
	}
	screenshot := MessagesFromLLM(batch[1])
	elements := MessagesFromLLM(batch[2])
	want := []Message{
		MessagesFromLLM(batch[0])[0], screenshot[0], elements[0], MessagesFromLLM(batch[3])[0],
		screenshot[1], elements[1],
	}
	check := func(t *testing.T, history []llms.Message, expected []Message) {
		t.Helper()
		payload, err := New("", "test").BuildPayload(nil, history, nil, nil)
		require.NoError(t, err)
		assert.Equal(t, expected, payload["messages"])
	}
	t.Run("end of history", func(t *testing.T) {
		check(t, batch, want)
	})
	t.Run("omitted message between results", func(t *testing.T) {
		history := append([]llms.Message{batch[0], batch[1], {Role: "user"}}, batch[2:]...)
		check(t, history, want)
	})
	t.Run("before the next user message", func(t *testing.T) {
		next := llms.Message{Role: "user", Content: content.FromText("continue")}
		check(t, append(batch, next), append(want, MessagesFromLLM(next)...))
	})
}
