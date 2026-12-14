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
		sseRequests := make(chan map[string]any, 1)
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode SSE request: %v", err)
			} else {
				sseRequests <- body
			}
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
		sseBody := <-sseRequests
		assert.Equal(t, false, sseBody["store"])
		assert.Equal(t, "max", sseBody["reasoning"].(map[string]any)["effort"])
		sseInput := sseBody["input"].([]any)
		require.Len(t, sseInput, 3)
		assert.Equal(t, "reasoning", sseInput[1].(map[string]any)["type"])
		assert.Equal(t, "rs_local_enc", sseInput[1].(map[string]any)["id"])
		assert.Equal(t, "enc-local", sseInput[1].(map[string]any)["encrypted_content"])
		assert.NotContains(t, sseInput[2].(map[string]any), "id", "msg_turn1 cleared because rs_foreign/rs_local_bare were omitted")

		// WebSocket end-to-end through real ws.Generate
		wsServer, wsRequests := captureWSRequestServer(t)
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
		wsBody := <-wsRequests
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
