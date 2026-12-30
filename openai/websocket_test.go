package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/coder/websocket"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
)

// newTestWSServer creates an httptest server that accepts a WebSocket upgrade
// and sends the provided SSE-style events as individual WebSocket messages.
func newTestWSServer(t *testing.T, events []string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Logf("websocket accept error: %v", err)
			return
		}
		defer conn.CloseNow()

		// Read the request message (response.create envelope).
		_, _, err = conn.Read(r.Context())
		if err != nil {
			t.Logf("websocket read request: %v", err)
			return
		}

		// Send each event as a separate text message.
		for _, ev := range events {
			if err := conn.Write(r.Context(), websocket.MessageText, []byte(ev)); err != nil {
				return
			}
		}
	}))
}

func wsEndpoint(server *httptest.Server) string {
	return "ws" + strings.TrimPrefix(server.URL, "http")
}

// captureWSRequestServer accepts one WebSocket response.create envelope, sends
// the decoded body on the returned channel, and completes the response.
func captureWSRequestServer(t *testing.T) (*httptest.Server, <-chan map[string]any) {
	t.Helper()
	requests := make(chan map[string]any, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Errorf("websocket accept error: %v", err)
			return
		}
		defer conn.CloseNow()

		_, raw, err := conn.Read(r.Context())
		if err != nil {
			t.Errorf("websocket read error: %v", err)
			return
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("websocket json error: %v", err)
			return
		}
		requests <- body

		for _, ev := range []string{
			`{"type":"response.created","response":{"id":"resp_ws_1"}}`,
			`{"type":"response.completed","response":{"id":"resp_ws_1"}}`,
		} {
			if err := conn.Write(r.Context(), websocket.MessageText, []byte(ev)); err != nil {
				return
			}
		}
	}))
	return server, requests
}

func TestWebSocketStream_BasicText(t *testing.T) {
	events := []string{
		`{"type":"response.created","response":{"id":"resp_1"}}`,
		`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`,
		`{"type":"response.output_text.delta","delta":"Hello"}`,
		`{"type":"response.output_text.delta","delta":" world"}`,
		`{"type":"response.completed","response":{"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":2,"cache_write_tokens":8},"output_tokens":5,"total_tokens":15}}}`,
	}

	server := newTestWSServer(t, events)
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	stream := provider.Generate(
		context.Background(),
		content.FromText("You are helpful"),
		[]llms.Message{{Role: "user", Content: content.FromText("Hi")}},
		nil, nil,
	)

	var texts []string
	for status := range stream.Iter() {
		if status == llms.StreamStatusText {
			texts = append(texts, stream.Text())
		}
	}

	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	joined := strings.Join(texts, "")
	if joined != "Hello world" {
		t.Fatalf("expected 'Hello world', got %q", joined)
	}

	usage := stream.Usage()
	if want := (llms.Usage{InputTokens: 10, CachedInputTokens: 2, CacheCreationInputTokens: 8, OutputTokens: 5}); usage != want {
		t.Fatalf("usage = %+v, want %+v", usage, want)
	}
}

func TestWebSocketStream_ToolCallStreaming(t *testing.T) {
	events := []string{
		`{"type":"response.created","response":{"id":"resp_tc"}}`,
		`{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","name":"get_weather","call_id":"call_1","arguments":""}}`,
		`{"type":"response.function_call_arguments.delta","delta":"{\"city\":"}`,
		`{"type":"response.function_call_arguments.delta","delta":"\"NYC\"}"}`,
		`{"type":"response.function_call_arguments.done","arguments":"{\"city\":\"NYC\"}"}`,
		`{"type":"response.completed","response":{"usage":{"input_tokens":20,"output_tokens":10,"total_tokens":30}}}`,
	}

	server := newTestWSServer(t, events)
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	stream := provider.Generate(
		context.Background(),
		content.FromText("You are helpful"),
		[]llms.Message{{Role: "user", Content: content.FromText("Weather?")}},
		nil, nil,
	)

	var beginCount, deltaCount, readyCount int
	for status := range stream.Iter() {
		switch status {
		case llms.StreamStatusToolCallBegin:
			beginCount++
		case llms.StreamStatusToolCallDelta:
			deltaCount++
		case llms.StreamStatusToolCallReady:
			readyCount++
		}
	}

	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	if beginCount != 1 {
		t.Fatalf("expected 1 tool call begin, got %d", beginCount)
	}
	if deltaCount != 2 {
		t.Fatalf("expected 2 tool call deltas, got %d", deltaCount)
	}
	if readyCount != 1 {
		t.Fatalf("expected 1 tool call ready, got %d", readyCount)
	}

	tc := stream.ToolCall()
	if tc.Name != "get_weather" {
		t.Fatalf("expected tool name 'get_weather', got %q", tc.Name)
	}
	if string(tc.Arguments) != `{"city":"NYC"}` {
		t.Fatalf("expected arguments '{\"city\":\"NYC\"}', got %q", string(tc.Arguments))
	}
}

func TestWebSocketStream_PreservesProviderFinalArgumentsSeparately(t *testing.T) {
	events := []string{
		`{"type":"response.created","response":{"id":"resp_tc"}}`,
		`{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","name":"get_weather","call_id":"call_1","arguments":""}}`,
		`{"type":"response.function_call_arguments.delta","delta":"{\"city\":\"NYC\"}"}`,
		`{"type":"response.function_call_arguments.done","arguments":"{\"city\":\"OSL\"}"}`,
		`{"type":"response.completed"}`,
	}
	toolCall, finalArguments, finalizationExpected := captureWebSocketToolArgumentFinalization(t, events)
	assert.JSONEq(t, `{"city":"NYC"}`, string(toolCall.Arguments))
	assert.True(t, finalizationExpected)
	assert.JSONEq(t, `{"city":"OSL"}`, string(finalArguments))
}

func TestWebSocketStream_DistinguishesMissingAndEmptyProviderFinalArguments(t *testing.T) {
	for _, test := range []struct {
		name      string
		doneEvent string
		wantEmpty bool
	}{
		{name: "no finalization event"},
		{name: "finalization event missing arguments", doneEvent: `{"type":"response.function_call_arguments.done"}`},
		{name: "observed empty arguments", doneEvent: `{"type":"response.function_call_arguments.done","arguments":""}`, wantEmpty: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			events := []string{
				`{"type":"response.created","response":{"id":"resp_tc"}}`,
				`{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","name":"get_weather","call_id":"call_1","arguments":""}}`,
				`{"type":"response.function_call_arguments.delta","delta":"{\"city\":\"NYC\"}"}`,
			}
			if test.doneEvent != "" {
				events = append(events, test.doneEvent)
			}
			events = append(events, `{"type":"response.completed"}`)

			_, finalArguments, finalizationExpected := captureWebSocketToolArgumentFinalization(t, events)
			assert.True(t, finalizationExpected)
			if test.wantEmpty {
				require.NotNil(t, finalArguments)
				assert.Empty(t, finalArguments)
				return
			}
			assert.Nil(t, finalArguments)
		})
	}
}

func captureWebSocketToolArgumentFinalization(
	t *testing.T,
	events []string,
) (llms.ToolCall, json.RawMessage, bool) {
	t.Helper()
	server := newTestWSServer(t, events)
	t.Cleanup(server.Close)

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	t.Cleanup(func() {
		_ = provider.Close()
	})

	stream := provider.Generate(
		context.Background(),
		content.FromText("You are helpful"),
		[]llms.Message{{Role: "user", Content: content.FromText("Weather?")}},
		nil, nil,
	)
	var finalArguments json.RawMessage
	var finalizationExpected bool
	for status := range stream.Iter() {
		if status == llms.StreamStatusToolCallReady {
			finalizer, ok := stream.(interface {
				ToolArgumentFinalization() (json.RawMessage, bool)
			})
			require.True(t, ok)
			finalArguments, finalizationExpected = finalizer.ToolArgumentFinalization()
		}
	}
	require.NoError(t, stream.Err())
	return stream.ToolCall(), finalArguments, finalizationExpected
}

func TestWebSocketStream_ChainingWithPreviousResponseID(t *testing.T) {
	// Channel to collect requests from the server handler.
	reqCh := make(chan json.RawMessage, 10)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()

		for {
			_, data, err := conn.Read(r.Context())
			if err != nil {
				return
			}
			reqCh <- json.RawMessage(append([]byte{}, data...))

			events := []string{
				`{"type":"response.created","response":{"id":"resp_1"}}`,
				`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`,
				`{"type":"response.output_text.delta","delta":"ok"}`,
				`{"type":"response.completed","response":{"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}}`,
			}
			for _, ev := range events {
				if err := conn.Write(r.Context(), websocket.MessageText, []byte(ev)); err != nil {
					return
				}
			}
		}
	}))
	defer server.Close()

	endpoint := "ws" + strings.TrimPrefix(server.URL, "http")
	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(endpoint, "Test")
	defer provider.Close()

	// First turn: user message.
	messages1 := []llms.Message{
		{Role: "user", Content: content.FromText("Hi")},
	}
	stream1 := provider.Generate(context.Background(), content.FromText("sys"), messages1, nil, nil)
	for range stream1.Iter() {
	}
	if err := stream1.Err(); err != nil {
		t.Fatalf("turn 1 error: %v", err)
	}

	// Second turn: add assistant + tool result messages (simulating tool loop).
	messages2 := []llms.Message{
		{Role: "user", Content: content.FromText("Hi")},
		{Role: "assistant", Content: content.FromText("ok"), ID: "msg_1"},
		{Role: "user", Content: content.FromText("Thanks")},
	}
	stream2 := provider.Generate(context.Background(), content.FromText("sys"), messages2, nil, nil)
	for range stream2.Iter() {
	}
	if err := stream2.Err(); err != nil {
		t.Fatalf("turn 2 error: %v", err)
	}

	// Collect requests.
	var receivedRequests []json.RawMessage
	for len(reqCh) > 0 {
		receivedRequests = append(receivedRequests, <-reqCh)
	}

	if len(receivedRequests) < 2 {
		t.Fatalf("expected 2 requests, got %d", len(receivedRequests))
	}

	var req2 struct {
		Type               string          `json:"type"`
		PreviousResponseID string          `json:"previous_response_id"`
		Input              json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal(receivedRequests[1], &req2); err != nil {
		t.Fatalf("unmarshal second request: %v", err)
	}
	if req2.PreviousResponseID != "resp_1" {
		t.Fatalf("expected previous_response_id 'resp_1', got %q", req2.PreviousResponseID)
	}
}

func TestWebSocketStream_ReasoningSummary(t *testing.T) {
	events := []string{
		`{"type":"response.created","response":{"id":"resp_r"}}`,
		`{"type":"response.output_item.added","item":{"type":"reasoning","id":"r_1"}}`,
		`{"type":"response.reasoning_summary_text.delta","delta":"Thinking...","item_id":"r_1"}`,
		`{"type":"response.reasoning_summary_text.done","text":"Thinking...","item_id":"r_1"}`,
		`{"type":"response.output_item.done","item":{"type":"reasoning","id":"r_1","summary":[{"type":"summary_text","text":"Thinking..."}]}}`,
		`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`,
		`{"type":"response.output_text.delta","delta":"Done"}`,
		`{"type":"response.completed","response":{"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}}`,
	}

	server := newTestWSServer(t, events)
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	stream := provider.Generate(
		context.Background(),
		content.FromText("sys"),
		[]llms.Message{{Role: "user", Content: content.FromText("think")}},
		nil, nil,
	)

	var thinkingCount, doneCount int
	for status := range stream.Iter() {
		switch status {
		case llms.StreamStatusThinking:
			thinkingCount++
		case llms.StreamStatusThinkingDone:
			doneCount++
		}
	}

	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	if thinkingCount < 1 {
		t.Fatalf("expected at least 1 thinking event, got %d", thinkingCount)
	}
	if doneCount != 1 {
		t.Fatalf("expected 1 thinking done event, got %d", doneCount)
	}
}

func TestWebSocketStream_ErrorEvent(t *testing.T) {
	events := []string{
		`{"type":"error","error":{"code":"invalid_request","message":"bad request"}}`,
	}

	server := newTestWSServer(t, events)
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	stream := provider.Generate(
		context.Background(),
		content.FromText("sys"),
		[]llms.Message{{Role: "user", Content: content.FromText("hi")}},
		nil, nil,
	)

	for range stream.Iter() {
	}

	if err := stream.Err(); err == nil {
		t.Fatal("expected error from error event")
	} else if !strings.Contains(err.Error(), "bad request") {
		t.Fatalf("expected 'bad request' in error, got: %v", err)
	}
}

func TestWebSocketStream_ResponseIDCaptured(t *testing.T) {
	events := []string{
		`{"type":"response.created","response":{"id":"resp_capture"}}`,
		`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`,
		`{"type":"response.output_text.delta","delta":"hello"}`,
		`{"type":"response.completed","response":{"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}`,
	}

	server := newTestWSServer(t, events)
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	stream := provider.Generate(
		context.Background(),
		content.FromText("sys"),
		[]llms.Message{{Role: "user", Content: content.FromText("hi")}},
		nil, nil,
	)

	for range stream.Iter() {
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}

	// After consuming the stream, the provider should have captured the response ID.
	if provider.lastResponseID != "resp_capture" {
		t.Fatalf("expected lastResponseID 'resp_capture', got %q", provider.lastResponseID)
	}
}

func TestWebSocketStream_ResetChain(t *testing.T) {
	provider := NewWebSocketResponsesAPI("test-token", "gpt-5")
	provider.lastResponseID = "resp_old"
	provider.lastMessageCount = 5

	provider.ResetChain()

	if provider.lastResponseID != "" {
		t.Fatalf("expected empty lastResponseID after reset, got %q", provider.lastResponseID)
	}
	if provider.lastMessageCount != 0 {
		t.Fatalf("expected 0 lastMessageCount after reset, got %d", provider.lastMessageCount)
	}
}

func TestWebSocketStream_ContextCancellation(t *testing.T) {
	// Server that sends one event then blocks forever.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()

		_, _, _ = conn.Read(r.Context())

		_ = conn.Write(r.Context(), websocket.MessageText,
			[]byte(`{"type":"response.created","response":{"id":"resp_hang"}}`))
		_ = conn.Write(r.Context(), websocket.MessageText,
			[]byte(`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`))
		_ = conn.Write(r.Context(), websocket.MessageText,
			[]byte(`{"type":"response.output_text.delta","delta":"partial"}`))

		// Keep the connection open by reading (will fail when client closes).
		for {
			_, _, err := conn.Read(r.Context())
			if err != nil {
				return
			}
		}
	}))
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	stream := provider.Generate(
		ctx,
		content.FromText("sys"),
		[]llms.Message{{Role: "user", Content: content.FromText("hi")}},
		nil, nil,
	)

	// Iterate and cancel after we get the first event.
	done := make(chan error, 1)
	go func() {
		for range stream.Iter() {
			cancel()
		}
		done <- stream.Err()
	}()

	err := <-done
	if err == nil {
		t.Fatal("expected context cancellation error")
	}
}

func TestWebSocketStream_ErrorStreamIterNoPanic(t *testing.T) {
	// Calling Iter() on an error stream (from a failed Generate) should not
	// panic, even without checking Err() first.
	stream := newWebSocketStreamError(fmt.Errorf("test error"))
	for range stream.Iter() {
		t.Fatal("should not yield any statuses")
	}
	if stream.Err() == nil || stream.Err().Error() != "test error" {
		t.Fatalf("expected 'test error', got %v", stream.Err())
	}
}

func TestWebSocketStream_WarmupChainsToFirstGenerate(t *testing.T) {
	reqCh := make(chan json.RawMessage, 10)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()

		for {
			_, data, err := conn.Read(r.Context())
			if err != nil {
				return
			}
			reqCh <- json.RawMessage(append([]byte{}, data...))

			// Check if this is a warmup (generate:false) or regular request.
			var envelope struct {
				Generate *bool `json:"generate"`
			}
			_ = json.Unmarshal(data, &envelope)

			var respID string
			if envelope.Generate != nil && !*envelope.Generate {
				respID = "resp_warmup"
			} else {
				respID = "resp_gen"
			}

			events := []string{
				`{"type":"response.created","response":{"id":"` + respID + `"}}`,
				`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`,
				`{"type":"response.output_text.delta","delta":"ok"}`,
				`{"type":"response.completed","response":{"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}`,
			}
			for _, ev := range events {
				if err := conn.Write(r.Context(), websocket.MessageText, []byte(ev)); err != nil {
					return
				}
			}
		}
	}))
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	// Warmup first.
	respID, err := provider.Warmup(context.Background(), "sys", nil)
	if err != nil {
		t.Fatalf("warmup error: %v", err)
	}
	if respID != "resp_warmup" {
		t.Fatalf("expected warmup resp ID 'resp_warmup', got %q", respID)
	}

	// First Generate should chain off the warmup response ID.
	stream := provider.Generate(
		context.Background(),
		content.FromText("sys"),
		[]llms.Message{{Role: "user", Content: content.FromText("Hi")}},
		nil, nil,
	)
	for range stream.Iter() {
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("generate error: %v", err)
	}

	// Drain the request channel and check the second request (Generate).
	var requests []json.RawMessage
	for len(reqCh) > 0 {
		requests = append(requests, <-reqCh)
	}

	if len(requests) < 2 {
		t.Fatalf("expected at least 2 requests (warmup + generate), got %d", len(requests))
	}

	var genReq struct {
		PreviousResponseID string `json:"previous_response_id"`
	}
	if err := json.Unmarshal(requests[1], &genReq); err != nil {
		t.Fatalf("unmarshal generate request: %v", err)
	}
	if genReq.PreviousResponseID != "resp_warmup" {
		t.Fatalf("expected previous_response_id 'resp_warmup', got %q", genReq.PreviousResponseID)
	}
}

func TestWebSocketProvider_CompanyAndModel(t *testing.T) {
	p := NewWebSocketResponsesAPI("token", "gpt-5")
	if p.Company() != "OpenAI" {
		t.Fatalf("expected company 'OpenAI', got %q", p.Company())
	}
	if p.Model() != "gpt-5" {
		t.Fatalf("expected model 'gpt-5', got %q", p.Model())
	}
}

func TestWebSocketStream_Warmup(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()

		// Read warmup request.
		_, data, err := conn.Read(r.Context())
		if err != nil {
			return
		}

		// Verify it has generate:false.
		var req map[string]any
		if err := json.Unmarshal(data, &req); err != nil {
			t.Logf("unmarshal warmup: %v", err)
			return
		}
		if gen, ok := req["generate"].(bool); !ok || gen {
			t.Errorf("expected generate:false in warmup request")
		}

		events := []string{
			`{"type":"response.created","response":{"id":"resp_warmup"}}`,
			`{"type":"response.completed","response":{"usage":{"input_tokens":0,"output_tokens":0,"total_tokens":0}}}`,
		}
		for _, ev := range events {
			if err := conn.Write(r.Context(), websocket.MessageText, []byte(ev)); err != nil {
				return
			}
		}
	}))
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").
		WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	respID, err := provider.Warmup(context.Background(), "You are helpful", nil)
	if err != nil {
		t.Fatalf("warmup error: %v", err)
	}
	if respID != "resp_warmup" {
		t.Fatalf("expected respID 'resp_warmup', got %q", respID)
	}
}

func TestWebSocketResponsesAPI_RequestsReasoningEncryptedContent(t *testing.T) {
	data, err := NewWebSocketResponsesAPI("test-token", "gpt-5").buildRequestEnvelope(nil, "sys", "", nil, nil)
	require.NoError(t, err)
	var payload map[string]any
	require.NoError(t, json.Unmarshal(data, &payload))
	assert.Equal(t, []any{"reasoning.encrypted_content"}, payload["include"])
}

// A WebSocket error event carries the HTTP status the request would have
// failed with, so it classifies like the HTTP error. The event is the one
// OpenAI sent (2026-10-05) for a reasoning ID it could not find.
func TestWebSocketStream_ErrorEventWithStatusIsHTTPError(t *testing.T) {
	server := newTestWSServer(t, []string{
		`{"type":"error","error":{"type":"invalid_request_error","code":null,"message":"Item with id 'rs_0645db6af0c67af0006ac3bacda14887d1b16c5fea754e94ff' not found. Items are not persisted when ` + "`store`" + ` is set to false. Try again with ` + "`store`" + ` set to true, or remove this item from your input.","param":"input"},"status":404}`,
	})
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	stream := provider.Generate(context.Background(), content.FromText("sys"), []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
	for range stream.Iter() {
	}

	var httpErr *llms.HTTPError
	require.ErrorAs(t, stream.Err(), &httpErr)
	assert.Equal(t, 404, httpErr.StatusCode)
	assert.Equal(t, "404 Not Found", httpErr.Status)
	assert.Equal(t, "invalid_request_error", httpErr.ErrorType)
	assert.Equal(t, "input", httpErr.Param)
	assert.True(t, httpErr.IsReplayRejected())
}

// newChainRefusingWSServer answers every request that chains to an earlier
// response with OpenAI's previous_response_not_found error (as sent live,
// 2026-10-05), or with errorEvent when it is set, and every other request with
// a completed response. It records each request it reads.
func newChainRefusingWSServer(t *testing.T, requests chan<- map[string]any, errorEvent string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()

		for n := 1; ; n++ {
			_, data, err := conn.Read(r.Context())
			if err != nil {
				return
			}
			var req map[string]any
			if err := json.Unmarshal(data, &req); err != nil {
				return
			}
			requests <- req

			events := []string{
				fmt.Sprintf(`{"type":"response.created","response":{"id":"resp_%d"}}`, n),
				`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`,
				`{"type":"response.output_text.delta","delta":"ok"}`,
				`{"type":"response.completed","response":{"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}}`,
			}
			if prev, _ := req["previous_response_id"].(string); prev != "" {
				events = []string{errorEvent}
				if errorEvent == "" {
					events = []string{fmt.Sprintf(`{"type":"error","error":{"type":"invalid_request_error","code":"previous_response_not_found","message":"Previous response with id '%s' not found.","param":"previous_response_id"},"status":400}`, prev)}
				}
			}
			for _, ev := range events {
				if err := conn.Write(r.Context(), websocket.MessageText, []byte(ev)); err != nil {
					return
				}
			}
		}
	}))
}

// When the server no longer holds the chained response, the stream sends the
// whole conversation once without previous_response_id instead of failing.
func TestWebSocketStream_ChainedResponseNotFoundResendsFullConversation(t *testing.T) {
	requests := make(chan map[string]any, 10)
	server := newChainRefusingWSServer(t, requests, "")
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	turn1 := []llms.Message{{Role: "user", Content: content.FromText("Hi")}}
	stream1 := provider.Generate(context.Background(), content.FromText("sys"), turn1, nil, nil)
	for range stream1.Iter() {
	}
	require.NoError(t, stream1.Err())

	turn2 := append(turn1,
		llms.Message{Role: "assistant", Content: content.FromText("ok"), ID: "msg_1"},
		llms.Message{Role: "user", Content: content.FromText("Thanks")},
	)
	stream2 := provider.Generate(context.Background(), content.FromText("sys"), turn2, nil, nil)
	var statuses []llms.StreamStatus
	for status := range stream2.Iter() {
		statuses = append(statuses, status)
	}
	require.NoError(t, stream2.Err())
	assert.Equal(t, "ok", stream2.Message().Content[0].(*content.Text).Text)
	assert.Contains(t, statuses, llms.StreamStatusMessageStart)

	require.Len(t, requests, 3)
	<-requests
	chained := <-requests
	assert.Equal(t, "resp_1", chained["previous_response_id"])
	assert.Len(t, chained["input"], 1)
	full := <-requests
	assert.NotContains(t, full, "previous_response_id")
	assert.Len(t, full["input"], 3)

	// The resent response becomes the next turn's chain.
	assert.Equal(t, "resp_3", provider.lastResponseID)
	assert.Equal(t, len(turn2), provider.lastMessageCount)
}

// Only previous_response_not_found is answered by resending: any other error
// on a chained request fails the stream as before.
func TestWebSocketStream_ChainedRequestOtherErrorIsNotResent(t *testing.T) {
	requests := make(chan map[string]any, 10)
	server := newChainRefusingWSServer(t, requests, `{"type":"error","error":{"type":"invalid_request_error","code":"invalid_encrypted_content","message":"The encrypted content gAAA...xxxx could not be verified.","param":null},"status":400}`)
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	turn1 := []llms.Message{{Role: "user", Content: content.FromText("Hi")}}
	stream1 := provider.Generate(context.Background(), content.FromText("sys"), turn1, nil, nil)
	for range stream1.Iter() {
	}
	require.NoError(t, stream1.Err())

	turn2 := append(turn1,
		llms.Message{Role: "assistant", Content: content.FromText("ok"), ID: "msg_1"},
		llms.Message{Role: "user", Content: content.FromText("Thanks")},
	)
	stream2 := provider.Generate(context.Background(), content.FromText("sys"), turn2, nil, nil)
	for range stream2.Iter() {
	}
	var httpErr *llms.HTTPError
	require.ErrorAs(t, stream2.Err(), &httpErr)
	assert.Equal(t, "invalid_encrypted_content", httpErr.ErrorCode)
	assert.Len(t, requests, 2)
}

// The WebSocket stream records the same provenance as HTTP: the endpoint's
// host, which is "api.openai.com" for both of OpenAI's endpoints.
func TestWebSocketStream_ReasoningRecordsProvenance(t *testing.T) {
	server := newTestWSServer(t, []string{
		`{"type":"response.created","response":{"id":"resp_1"}}`,
		`{"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1","summary":[]}}`,
		`{"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"gAAAAenc","summary":[]}}`,
		`{"type":"response.completed","response":{}}`,
	})
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	stream := provider.Generate(context.Background(), content.FromText("sys"), []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
	var last content.Thought
	for status := range stream.Iter() {
		if status == llms.StreamStatusThinking {
			last = stream.Thought()
		}
	}
	require.NoError(t, stream.Err())

	want := content.Thought{ID: "rs_1", Encrypted: "gAAAAenc", Summary: true, Metadata: map[string]string{
		"openai:reasoning_format":   "openai-responses-v1",
		"openai:reasoning_endpoint": strings.TrimPrefix(server.URL, "http://"),
	}}
	assert.Equal(t, want, last)
	assert.Equal(t, &want, stream.Message().Content[0])
}

// A turn chained to a warmup response is resent with the whole conversation
// when the server no longer holds the warmup response.
func TestWebSocketStream_WarmupChainNotFoundResendsFullConversation(t *testing.T) {
	requests := make(chan map[string]any, 10)
	server := newChainRefusingWSServer(t, requests, "")
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	responseID, err := provider.Warmup(context.Background(), "sys", nil)
	require.NoError(t, err)
	require.Equal(t, "resp_1", responseID)

	messages := []llms.Message{{Role: "user", Content: content.FromText("Hi")}}
	stream := provider.Generate(context.Background(), content.FromText("sys"), messages, nil, nil)
	for range stream.Iter() {
	}
	require.NoError(t, stream.Err())

	require.Len(t, requests, 3)
	<-requests
	chained := <-requests
	assert.Equal(t, "resp_1", chained["previous_response_id"])
	full := <-requests
	assert.NotContains(t, full, "previous_response_id")
	assert.Len(t, full["input"], 1)
	assert.Equal(t, "resp_3", provider.lastResponseID)
}

// A request rebuilt after a reconnect does not chain, so its stream has
// nothing to resend.
func TestWebSocketStream_ReconnectDoesNotChain(t *testing.T) {
	requests := make(chan map[string]any, 10)
	server := newChainRefusingWSServer(t, requests, "")
	defer server.Close()

	provider := NewWebSocketResponsesAPI("test-token", "gpt-5").WithEndpoint(wsEndpoint(server), "Test")
	defer provider.Close()

	turn1 := []llms.Message{{Role: "user", Content: content.FromText("Hi")}}
	stream1 := provider.Generate(context.Background(), content.FromText("sys"), turn1, nil, nil)
	for range stream1.Iter() {
	}
	require.NoError(t, stream1.Err())

	// Break the connection under the provider so the chained write fails.
	provider.conn.CloseNow()

	turn2 := append(turn1,
		llms.Message{Role: "assistant", Content: content.FromText("ok"), ID: "msg_1"},
		llms.Message{Role: "user", Content: content.FromText("Thanks")},
	)
	stream2 := provider.Generate(context.Background(), content.FromText("sys"), turn2, nil, nil)
	wsStream, ok := stream2.(*WebSocketStream)
	require.True(t, ok)
	assert.Nil(t, wsStream.resendUnchained)
	for range stream2.Iter() {
	}
	require.NoError(t, stream2.Err())

	require.Len(t, requests, 2)
	<-requests
	full := <-requests
	assert.NotContains(t, full, "previous_response_id")
	assert.Len(t, full["input"], 3)
}

func TestWebSocketResponsesAPI_Failed(t *testing.T) {
	for _, operation := range []string{"generate", "warmup"} {
		t.Run(operation, func(t *testing.T) {
			server := newTestWSServer(t, []string{
				`{"type":"response.created","response":{"id":"resp_1"}}`,
				`{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"Generation failed"}}}`,
			})
			defer server.Close()
			provider := NewWebSocketResponsesAPI("test-token", "gpt-5").WithEndpoint(wsEndpoint(server), "Test")
			defer provider.Close()

			ctx := context.Background()
			if operation == "warmup" {
				id, err := provider.Warmup(ctx, "sys", nil)
				assert.Empty(t, id)
				require.ErrorContains(t, err, "Generation failed")
				return
			}

			stream := provider.Generate(ctx, content.FromText("sys"), []llms.Message{{Role: "user", Content: content.FromText("hi")}}, nil, nil)
			for range stream.Iter() {
			}
			require.ErrorContains(t, stream.Err(), "Generation failed")
		})
	}
}
