package google

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
)

// Google bills thinking as output but reports it in thoughtsTokenCount, apart
// from candidatesTokenCount, so a usage that reads only the candidates leaves
// every thought unbilled.
func TestStreamUsageCountsThoughtsAsOutput(t *testing.T) {
	streamResp := `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Let me think.","thought":true}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":7,"thoughtsTokenCount":412,"totalTokenCount":539}}

`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(streamResp))
	}))
	defer server.Close()

	model := New("gemini-3.5-flash").WithGeminiAPI("fake-key").WithThinking(2048)
	model.SetHTTPClient(server.Client())
	model.endpoint = server.URL

	stream := model.Generate(context.Background(), nil, []llms.Message{
		{Role: "user", Content: content.FromText("hi")},
	}, nil, nil)
	stream.Iter()(func(llms.StreamStatus) bool { return true })
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	got := stream.Usage()
	want := llms.Usage{InputTokens: 120, OutputTokens: 7 + 412, ReasoningTokens: 412}
	if got != want {
		t.Fatalf("Usage() = %+v, want %+v", got, want)
	}
}

func TestStreamUsageWithoutThoughts(t *testing.T) {
	streamResp := `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":3,"totalTokenCount":13}}

`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(streamResp))
	}))
	defer server.Close()

	model := New("gemini-3.1-flash-lite").WithGeminiAPI("fake-key")
	model.SetHTTPClient(server.Client())
	model.endpoint = server.URL

	stream := model.Generate(context.Background(), nil, []llms.Message{
		{Role: "user", Content: content.FromText("hi")},
	}, nil, nil)
	stream.Iter()(func(llms.StreamStatus) bool { return true })
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	got := stream.Usage()
	want := llms.Usage{InputTokens: 10, OutputTokens: 3}
	if got != want {
		t.Fatalf("Usage() = %+v, want %+v", got, want)
	}
}
