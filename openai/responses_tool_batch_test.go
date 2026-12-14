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
				if img, ok := v.Content[0].(InputImage); ok {
					shape = append(shape, v.Role+":"+img.ImageURL)
					continue
				}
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

func TestConvertMessagesToInput_ToolResultImagesFollowTheirBatch(t *testing.T) {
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
				"user",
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
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			items, err := convertMessagesToInput(tc.messages, newInputConversion(tc.messages, "https://aiplatform.googleapis.com/v1/responses"))
			require.NoError(t, err)
			assert.Equal(t, tc.want, responsesShape(items))
		})
	}
}

func TestResponsesAPI_StatelessDropsNonReplayableReasoning(t *testing.T) {
	const vertexEndpoint = "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/meta/v1/responses"
	sameOrigin := map[string]string{
		reasoningFormatKey:   responsesReasoningFormat,
		reasoningEndpointKey: "aiplatform.googleapis.com",
	}
	otherOrigin := map[string]string{
		reasoningFormatKey:   responsesReasoningFormat,
		reasoningEndpointKey: "api.openai.com",
	}

	messages := []llms.Message{
		{Role: "user", Content: content.FromText("hi")},
		{
			Role: "assistant",
			Content: content.Content{
				&content.Thought{ID: "rs_from_openrouter", Encrypted: "enc-or"},
				&content.Thought{ID: "rs_from_openai", Encrypted: "enc-oai", Metadata: otherOrigin},
				&content.Thought{ID: "rs_from_vertex", Encrypted: "enc-vtx", Metadata: sameOrigin},
				&content.Text{Text: "hello"},
			},
		},
	}

	t.Run("store=false omits thoughts whose encrypted content cannot replay", func(t *testing.T) {
		var body struct {
			Input     []map[string]any `json:"input"`
			Reasoning map[string]any   `json:"reasoning"`
		}
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"type\":\"response.completed\"}\n\n"))
		}))
		defer ts.Close()

		// Use vertexEndpoint host via newInputConversion directly, plus full HTTP check via ts.URL.
		statelessCfg := responsesConfig{store: false}
		conv := statelessCfg.newInputConversion(messages, vertexEndpoint)
		items, err := convertMessagesToInput(messages, conv)
		require.NoError(t, err)
		assert.Equal(t, []string{"user", "reasoning:enc:rs_from_vertex", "assistant"}, responsesShape(items))

		// Verify end-to-end through Generate with WithStore(false) and a foreign thought.
		stream := NewResponsesAPI("", "muse-ember-1.0").
			WithEndpoint(ts.URL, "Google").
			WithStore(false).
			WithThinking(EffortMax).
			Generate(context.Background(), content.FromText("sys"), messages, nil, nil)
		for range stream.Iter() {
		}
		require.NoError(t, stream.Err())
		// All three thoughts are foreign to ts.URL, so only user + assistant remain.
		require.Len(t, body.Input, 2)
		for _, item := range body.Input {
			assert.NotEqual(t, "reasoning", item["type"])
		}
		assert.Equal(t, "max", body.Reasoning["effort"])
	})

	t.Run("store=true preserves ID-only replay for legacy thoughts", func(t *testing.T) {
		statefulCfg := responsesConfig{store: true}
		conv := statefulCfg.newInputConversion(messages, vertexEndpoint)
		items, err := convertMessagesToInput(messages, conv)
		require.NoError(t, err)
		assert.Equal(t, []string{
			"user",
			"reasoning:rs_from_openrouter",
			"reasoning:rs_from_openai",
			"reasoning:enc:rs_from_vertex",
			"assistant",
		}, responsesShape(items))
	})
}
