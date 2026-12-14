package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func responsesShape(items []ResponseInput) []string {
	shape := make([]string, 0, len(items))
	for _, item := range items {
		switch v := item.(type) {
		case FunctionCall:
			shape = append(shape, "fc:"+v.CallID)
		case FunctionCallOutput:
			shape = append(shape, "fc_out:"+v.CallID)
		case CustomToolCall:
			shape = append(shape, "custom_fc:"+v.CallID)
		case CustomToolCallOutput:
			shape = append(shape, "custom_out:"+v.CallID)
		case InputMessage:
			if len(v.Content) > 0 {
				parts := make([]string, 0, len(v.Content))
				for _, p := range v.Content {
					switch part := p.(type) {
					case InputImage:
						parts = append(parts, part.ImageURL)
					case InputText:
						parts = append(parts, "text:"+part.Text)
					case InputFile:
						parts = append(parts, "file:"+part.Filename)
					default:
						parts = append(parts, "part")
					}
				}
				shape = append(shape, v.Role+":"+strings.Join(parts, "+"))
				continue
			}
			shape = append(shape, v.Role)
		case Reasoning:
			if v.EncryptedContent != "" {
				shape = append(shape, "reasoning:enc:"+v.ID)
			} else {
				shape = append(shape, "reasoning:"+v.ID)
			}
		case OutputMessage:
			shape = append(shape, "assistant")
		default:
			shape = append(shape, "other")
		}
	}
	return shape
}

func TestConvertMessages_ToolResultImagesFollowTheirBatch(t *testing.T) {
	testCases := []struct {
		name     string
		messages []llms.Message
		want     []string
	}{
		{
			name: "image in the first of three results",
			messages: []llms.Message{
				assistantCalling("a", "b", "c"),
				toolResult("a", "img-a"), toolResult("b", ""), toolResult("c", ""),
			},
			want: []string{"fc:a", "fc:b", "fc:c", "fc_out:a", "fc_out:b", "fc_out:c", "user:img-a"},
		},
		{
			name: "images in two results keep their order",
			messages: []llms.Message{
				assistantCalling("a", "b", "c"),
				toolResult("a", "img-a"), toolResult("b", ""), toolResult("c", "img-c"),
			},
			want: []string{"fc:a", "fc:b", "fc:c", "fc_out:a", "fc_out:b", "fc_out:c", "user:img-a", "user:img-c"},
		},
		{
			name: "each batch's images stay with that batch",
			messages: []llms.Message{
				assistantCalling("a", "b"),
				toolResult("a", "img-a"), toolResult("b", ""),
				assistantCalling("c", "d"),
				toolResult("c", ""), toolResult("d", "img-d"),
				{Role: "user", Content: content.FromText("next")},
			},
			want: []string{
				"fc:a", "fc:b", "fc_out:a", "fc_out:b", "user:img-a",
				"fc:c", "fc:d", "fc_out:c", "fc_out:d", "user:img-d",
				"user:text:next",
			},
		},
		{
			name: "a single result puts function_call_output before its image",
			messages: []llms.Message{
				assistantCalling("a"),
				toolResult("a", "img-a"),
			},
			want: []string{"fc:a", "fc_out:a", "user:img-a"},
		},
		{
			name: "omitted empty assistant message between tool results keeps batch open",
			messages: []llms.Message{
				assistantCalling("a", "b"),
				toolResult("a", "img-a"),
				{Role: "assistant"},
				toolResult("b", ""),
			},
			want: []string{"fc:a", "fc:b", "fc_out:a", "fc_out:b", "user:img-a"},
		},
		{
			name: "custom tool call outputs stay contiguous before held images",
			messages: []llms.Message{
				{
					Role: "assistant",
					ToolCalls: []llms.ToolCall{
						{ID: "c1", Name: "patch", Arguments: json.RawMessage(`"diff"`), Metadata: map[string]string{"openai:item_type": "custom_tool_call", "openai:item_id": "item_c1"}},
						{ID: "f2", Name: "read", Arguments: json.RawMessage(`{}`)},
					},
				},
				toolResult("c1", "img-c1"),
				toolResult("f2", ""),
			},
			want: []string{"custom_fc:c1", "fc:f2", "custom_out:c1", "fc_out:f2", "user:img-c1"},
		},
		{
			name: "error tool result with image stays grouped with its batch",
			messages: []llms.Message{
				assistantCalling("a", "b"),
				{
					Role:       "tool",
					ToolCallID: "a",
					IsError:    true,
					Content: content.Content{
						&content.Text{Text: "failed"},
						&content.ImageURL{URL: "img-err"},
					},
				},
				toolResult("b", ""),
			},
			want: []string{"fc:a", "fc:b", "fc_out:a", "fc_out:b", "user:img-err"},
		},
		{
			name: "multi-item secondary tool content stays ordered in one user message after batch",
			messages: []llms.Message{
				assistantCalling("a", "b"),
				{
					Role:       "tool",
					ToolCallID: "a",
					Content: content.Content{
						&content.Text{Text: "ok"},
						&content.ImageURL{URL: "img-1"},
						&content.Text{Text: "caption"},
						&content.DocumentURL{URL: "https://example.com/spec.pdf"},
					},
				},
				toolResult("b", ""),
			},
			want: []string{"fc:a", "fc:b", "fc_out:a", "fc_out:b", "user:img-1+text:caption+file:document.pdf"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			api := NewResponsesAPI("", "muse-ember-1.0").WithEndpoint("https://aiplatform.googleapis.com/v1/responses", "Vertex")
			items, err := api.newInputConversion(tc.messages, api.endpoint).convertMessages(tc.messages)
			require.NoError(t, err)
			assert.Equal(t, tc.want, responsesShape(items))
			if tc.name == "error tool result with image stays grouped with its batch" {
				out, ok := items[2].(FunctionCallOutput)
				require.True(t, ok)
				assert.JSONEq(t, `{"error":"failed"}`, out.Output)
			}
		})
	}
}

func TestResponsesAPI_GenerateToolBatchOrderEndToEnd(t *testing.T) {
	messages := []llms.Message{
		{Role: "user", Content: content.FromText("check both")},
		assistantCalling("a", "b"),
		toolResult("a", "img-a"),
		toolResult("b", ""),
	}

	wireItemOrder := func(input []any) []string {
		out := make([]string, 0, len(input))
		for _, raw := range input {
			m := raw.(map[string]any)
			typ := m["type"].(string)
			switch typ {
			case "function_call":
				out = append(out, "fc:"+m["call_id"].(string))
			case "function_call_output":
				out = append(out, "fc_out:"+m["call_id"].(string))
			case "message":
				out = append(out, m["role"].(string))
			default:
				out = append(out, typ)
			}
		}
		return out
	}

	wantOrder := []string{"user", "fc:a", "fc:b", "fc_out:a", "fc_out:b", "user"}

	t.Run("SSE", func(t *testing.T) {
		requests := make(chan map[string]any, 1)
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode SSE request: %v", err)
			} else {
				requests <- body
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"type\":\"response.completed\"}\n\n"))
		}))
		defer ts.Close()

		stream := NewResponsesAPI("", "muse-ember-1.0").
			WithEndpoint(ts.URL, "Vertex").
			Generate(context.Background(), content.FromText("sys"), messages, nil, nil)
		for range stream.Iter() {
		}
		require.NoError(t, stream.Err())
		body := <-requests
		assert.Equal(t, wantOrder, wireItemOrder(body["input"].([]any)))
	})

	t.Run("WebSocket", func(t *testing.T) {
		wsServer, requests := captureWSRequestServer(t)
		defer wsServer.Close()

		ws := NewWebSocketResponsesAPI("", "muse-ember-1.0").WithEndpoint(wsEndpoint(wsServer), "Vertex")
		defer ws.Close()

		stream := ws.Generate(context.Background(), content.FromText("sys"), messages, nil, nil)
		for range stream.Iter() {
		}
		require.NoError(t, stream.Err())
		body := <-requests
		assert.Equal(t, wantOrder, wireItemOrder(body["input"].([]any)))
	})
}
