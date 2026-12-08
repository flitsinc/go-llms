package openai

import (
	"encoding/json"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func assistantCalling(ids ...string) llms.Message {
	calls := make([]llms.ToolCall, 0, len(ids))
	for _, id := range ids {
		calls = append(calls, llms.ToolCall{ID: id, Name: "tool_" + id, Arguments: json.RawMessage(`{}`)})
	}
	return llms.Message{Role: "assistant", ToolCalls: calls}
}

func toolResult(id string, imageURL string) llms.Message {
	c := content.Content{&content.JSON{Data: json.RawMessage(`{"ok":true}`)}}
	if imageURL != "" {
		c = append(c, &content.ImageURL{URL: imageURL})
	}
	return llms.Message{Role: "tool", ToolCallID: id, Content: c}
}

// encodedShape names each encoded message by role plus its tool call id or
// image URL, so a test reads as the order the provider receives.
func encodedShape(messages []Message) []string {
	shape := make([]string, 0, len(messages))
	for _, m := range messages {
		switch {
		case m.Role == "tool":
			shape = append(shape, "tool:"+m.ToolCallID)
		case len(m.ToolCalls) > 0:
			shape = append(shape, "assistant:calls")
		case len(m.Content) > 0 && m.Content[0].ImageURL != nil:
			shape = append(shape, m.Role+":"+m.Content[0].ImageURL.URL)
		default:
			shape = append(shape, m.Role)
		}
	}
	return shape
}

// A tool result's image goes in a user message after the last tool message of
// its batch, never between the batch's tool messages (ISS-2164).
func TestBuildPayload_ToolResultImagesFollowTheirBatch(t *testing.T) {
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
			want: []string{"assistant:calls", "tool:a", "tool:b", "tool:c", "user:img-a"},
		},
		{
			name: "images in two results keep their order",
			messages: []llms.Message{
				assistantCalling("a", "b", "c"),
				toolResult("a", "img-a"), toolResult("b", ""), toolResult("c", "img-c"),
			},
			want: []string{"assistant:calls", "tool:a", "tool:b", "tool:c", "user:img-a", "user:img-c"},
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
				"assistant:calls", "tool:a", "tool:b", "user:img-a",
				"assistant:calls", "tool:c", "tool:d", "user:img-d",
				"user",
			},
		},
		{
			name: "a single result with an image is unchanged",
			messages: []llms.Message{
				assistantCalling("a"),
				toolResult("a", "img-a"),
			},
			want: []string{"assistant:calls", "tool:a", "user:img-a"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			payload, err := NewChatCompletionsAPI("", "test-model").BuildPayload(nil, tc.messages, nil, nil)
			require.NoError(t, err)
			assert.Equal(t, tc.want, encodedShape(payload["messages"].([]Message)))
		})
	}
}
