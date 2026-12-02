package openrouter

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// requestCapture answers every request with sse and records it.
type requestCapture struct {
	sse      string
	requests []*http.Request
	bodies   []map[string]json.RawMessage
}

func (c *requestCapture) RoundTrip(req *http.Request) (*http.Response, error) {
	raw, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal(raw, &body); err != nil {
		return nil, err
	}
	c.requests = append(c.requests, req)
	c.bodies = append(c.bodies, body)
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(c.sse)),
		Request:    req,
	}, nil
}

func TestNewResponses_SendsToOpenRouterWithItsRouting(t *testing.T) {
	capture := &requestCapture{sse: ": OPENROUTER PROCESSING\n\n" +
		"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"Hi\"}\n\n" +
		"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"gen-1\",\"usage\":{\"input_tokens\":10,\"input_tokens_details\":{\"cached_tokens\":2,\"cache_write_tokens\":8},\"output_tokens\":1,\"cost\":0.001}}}\n\n" +
		"data: [DONE]\n\n"}
	m := NewResponses("or-key", "openai/gpt-6-luna").
		WithCustomPayloadValue("provider", map[string]any{"order": []string{"openai", "azure"}, "allow_fallbacks": false})
	m.SetHTTPClient(&http.Client{Transport: capture})
	assert.Equal(t, "OpenRouter", m.Company())

	stream := m.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
	stream.Iter()(func(llms.StreamStatus) bool { return true })
	require.NoError(t, stream.Err())
	assert.Equal(t, content.Content{&content.Text{Text: "Hi"}}, stream.Message().Content)
	// OpenRouter reports cache writes, which OpenAI itself does not.
	assert.Equal(t, llms.Usage{InputTokens: 10, CachedInputTokens: 2, CacheCreationInputTokens: 8, OutputTokens: 1}, stream.Usage())

	require.Len(t, capture.requests, 1)
	assert.Equal(t, ResponsesEndpoint, capture.requests[0].URL.String())
	assert.Equal(t, "Bearer or-key", capture.requests[0].Header.Get("Authorization"))
	assert.JSONEq(t, `"openai/gpt-6-luna"`, string(capture.bodies[0]["model"]))
	assert.JSONEq(t, `{"order":["openai","azure"],"allow_fallbacks":false}`, string(capture.bodies[0]["provider"]))
}

// The client checks images against the limits of the model's vendor, which
// can be tighter than OpenAI's own.
func TestNewResponses_ChecksTheVendorsImageLimits(t *testing.T) {
	capture := &requestCapture{}
	m := NewResponses("or-key", "google/gemini-3-pro-image-preview")
	m.SetHTTPClient(&http.Client{Transport: capture})
	var images content.Content
	for range 15 {
		images = append(images, &content.ImageURL{URL: "https://example.com/a.png"})
	}

	stream := m.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: images}}, nil, nil)
	stream.Iter()(func(llms.StreamStatus) bool { return true })
	var limitErr *llms.ImageLimitError
	require.ErrorAs(t, stream.Err(), &limitErr)
	assert.Empty(t, capture.requests, "a refused request must not be sent")
}
