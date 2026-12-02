package openrouter

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewResponses_SendsRoutingAndCompactionAndReturnsCheckpoint(t *testing.T) {
	type captured struct {
		header http.Header
		body   map[string]json.RawMessage
	}
	ch := make(chan captured, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(raw, &body))
		ch <- captured{header: r.Header.Clone(), body: body}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, ": OPENROUTER PROCESSING\n\n"+
			"data: {\"type\":\"response.created\",\"response\":{\"id\":\"gen-1\"}}\n\n"+
			"data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"compaction\",\"id\":\"cmp_1\",\"encrypted_content\":\"gAAAAenc\"}}\n\n"+
			"data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\",\"role\":\"assistant\"}}\n\n"+
			"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"Hi\"}\n\n"+
			"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"gen-1\",\"usage\":{\"input_tokens\":100,\"output_tokens\":5,\"input_tokens_details\":{\"cached_tokens\":25},\"cost\":0.001}}}\n\n"+
			"data: [DONE]\n\n")
	}))
	defer ts.Close()

	provider := map[string]any{"order": []string{"openai", "azure"}, "allow_fallbacks": false}
	m := NewResponses("or-key", "openai/gpt-6-luna").
		WithEndpoint(ts.URL, "OpenRouter").
		WithStore(false).
		WithCustomPayloadValue("provider", provider).
		WithContextCompaction(openai.ContextCompaction{TriggerInputTokens: 232000})
	assert.Equal(t, "OpenRouter", m.Company())

	stream := m.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
	stream.Iter()(func(llms.StreamStatus) bool { return true })
	require.NoError(t, stream.Err())

	req := <-ch
	assert.Equal(t, "Bearer or-key", req.header.Get("Authorization"))
	assert.JSONEq(t, `"openai/gpt-6-luna"`, string(req.body["model"]))
	assert.JSONEq(t, `{"order":["openai","azure"],"allow_fallbacks":false}`, string(req.body["provider"]))
	assert.JSONEq(t, `[{"type":"compaction","compact_threshold":232000}]`, string(req.body["context_management"]))
	assert.JSONEq(t, `false`, string(req.body["store"]))

	assert.Equal(t, content.Content{
		&content.Compaction{Provider: content.CompactionProviderOpenAI, ID: "cmp_1", Encrypted: "gAAAAenc"},
		&content.Text{Text: "Hi"},
	}, stream.Message().Content)
	assert.Equal(t, 100, stream.Usage().InputTokens)
	assert.Equal(t, 25, stream.Usage().CachedInputTokens)
}
