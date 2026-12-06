package typesafe

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/metalim/jsonmap"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
)

// objectSchema builds a root schema whose properties are all required, which
// is what a structured-output caller normally sends.
func objectSchema(props ...struct {
	name   string
	schema tools.ValueSchema
}) *tools.ValueSchema {
	m := jsonmap.New()
	var required []string
	for _, p := range props {
		m.Set(p.name, p.schema)
		required = append(required, p.name)
	}
	return &tools.ValueSchema{Type: "object", Properties: m, Required: required}
}

func prop(name string, schema tools.ValueSchema) struct {
	name   string
	schema tools.ValueSchema
} {
	return struct {
		name   string
		schema tools.ValueSchema
	}{name, schema}
}

// reviewSchema is the shape a lint-style caller sends: two Nouls rendered as
// booleans, one rendered as a probability, and one Choice.
func reviewSchema() *tools.ValueSchema {
	return objectSchema(
		prop("exposes_pii", tools.ValueSchema{Type: "boolean", Description: "Does the new code expose personal data under a broad read policy?"}),
		prop("widens_access", tools.ValueSchema{Type: "boolean", Description: "Does the new policy grant broader access than the old one?"}),
		prop("confidence", tools.ValueSchema{Type: "number", Description: "Is the reviewed code clearly unsafe?"}),
		prop("severity", tools.ValueSchema{Type: "string", Enum: []any{"error", "warning", "info"}, Description: "How serious is the worst finding?"}),
	)
}

func collect(t *testing.T, stream llms.ProviderStream) []llms.StreamStatus {
	t.Helper()
	var statuses []llms.StreamStatus
	for status := range stream.Iter() {
		statuses = append(statuses, status)
	}
	return statuses
}

func TestGenerateRoundTrip(t *testing.T) {
	var captured capturedRequest
	var authorization string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		authorization = r.Header.Get("Authorization")
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		require.NoError(t, json.Unmarshal(body, &captured))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"model": "jev-1.13.0",
			"answers": {
				"exposes_pii": {"type": "noul", "noul": 0.93},
				"widens_access": {"type": "noul", "noul": 0.12},
				"confidence": {"type": "noul", "noul": 0.81},
				"severity": {"type": "choice", "choice": "error", "probabilities": {"error": 0.7, "warning": 0.2, "info": 0.1}, "confidence": 0.66}
			},
			"usage": {"input_tokens": 312, "output_tokens": 48}
		}`))
	}))
	defer server.Close()

	model := New("secret", "jev-1.13.0").WithEndpoint(server.URL, "Test")
	stream := model.Generate(
		context.Background(),
		content.FromText("You review data model changes."),
		[]llms.Message{
			{Role: "user", Content: content.FromText("const User = MVC.createModel()")},
		},
		nil,
		reviewSchema(),
	)
	require.NoError(t, stream.Err())

	assert.Equal(t, "Bearer secret", authorization)
	assert.Equal(t, "jev-1.13.0", captured.Model)

	// The state names its parts instead of flattening everything to a string.
	assert.JSONEq(t, `{
		"system": "You review data model changes.",
		"messages": [{"role": "user", "content": "const User = MVC.createModel()"}]
	}`, string(captured.State))

	// Every property became a question with the description as instructions,
	// and the enum became the choice criteria.
	require.Len(t, captured.Questions, 4)
	assert.Equal(t, Question{Type: "noul", Instructions: "Does the new code expose personal data under a broad read policy?"}, captured.Questions["exposes_pii"])
	assert.Equal(t, "choice", captured.Questions["severity"].Type)
	assert.Equal(t, map[string]*string{"error": nil, "warning": nil, "info": nil}, captured.Questions["severity"].Criteria)

	// The answer is delivered as one message-start plus one text chunk holding
	// the object the schema described, in schema order, with each property
	// rendered in its declared type.
	assert.Equal(t, []llms.StreamStatus{llms.StreamStatusMessageStart, llms.StreamStatusText}, collect(t, stream))
	assert.Equal(t, `{"exposes_pii":true,"widens_access":false,"confidence":0.81,"severity":"error"}`, stream.Text())
	assert.Equal(t, "assistant", stream.Message().Role)
	assert.Equal(t, llms.Usage{InputTokens: 312, OutputTokens: 48}, stream.Usage())

	// The distributions behind the rendered answer stay reachable.
	response := stream.(*Stream).Response()
	require.NotNil(t, response)
	assert.InDelta(t, 0.66, *response.Answers["severity"].Confidence, 1e-9)
	assert.InDelta(t, 0.7, response.Answers["severity"].Probabilities["error"], 1e-9)
}

// capturedRequest is the wire request as a test server sees it, with the
// state kept raw because it is an object or an array depending on the content.
type capturedRequest struct {
	State     json.RawMessage     `json:"state"`
	Model     string              `json:"model"`
	Questions map[string]Question `json:"questions"`
}

func TestGenerateSendsImagesAtTheTopOfTheState(t *testing.T) {
	var captured capturedRequest
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		require.NoError(t, json.Unmarshal(body, &captured))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model": "luna-decisions", "answers": {"color": {"type": "choice", "choice": "green", "probabilities": {"red": 0, "green": 1}, "confidence": 1}}, "usage": {"input_tokens": 137, "output_tokens": 0}}`))
	}))
	defer server.Close()

	var schema tools.ValueSchema
	require.NoError(t, json.Unmarshal([]byte(`{"type":"object","properties":{"color":{"type":"string","enum":["red","green"],"description":"Which colour fills the image?"}},"required":["color"]}`), &schema))
	model := New("secret", "luna-decisions").WithEndpoint(server.URL, "Test")
	stream := model.Generate(
		context.Background(),
		content.FromText("You judge a page."),
		[]llms.Message{{Role: "user", Content: content.FromTextAndImage("Look at the image.", "data:image/png;base64,AAAA")}},
		nil,
		&schema,
	)
	require.NoError(t, stream.Err())

	// On the wire the state is an array: the image part first, then the
	// conversation with the text that came with the image.
	assert.JSONEq(t, `[
		{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
		{"system": "You judge a page.", "messages": [{"role": "user", "content": "Look at the image."}]}
	]`, string(captured.State))
	assert.Equal(t, `{"color":"green"}`, stream.Text())
}

func TestStateEmbedsStructuredContent(t *testing.T) {
	state, err := stateFromLLM(nil, []llms.Message{
		{Role: "user", Content: content.FromRawJSON(json.RawMessage(`{"model":{"fields":[{"name":"email","type":"Email"}]}}`))},
	})
	require.NoError(t, err)
	stateJSON, err := json.Marshal(state)
	require.NoError(t, err)
	// JSON content is embedded as JSON, not as an escaped string, so the model
	// sees named fields. Content that is not all text becomes an array of
	// parts, even when there is only one part.
	assert.JSONEq(t, `{"messages": [{"role": "user", "content": [{"model": {"fields": [{"name": "email", "type": "Email"}]}}]}]}`, string(stateJSON))

	// Mixed content keeps its order, with the surrounding text as its own
	// parts rather than glued onto the JSON.
	var mixed content.Content
	mixed.Append("before")
	mixed = append(mixed, content.FromRawJSON(json.RawMessage(`{"a":1}`))...)
	mixed.Append("after")
	state, err = stateFromLLM(nil, []llms.Message{{Role: "user", Content: mixed}})
	require.NoError(t, err)
	stateJSON, err = json.Marshal(state)
	require.NoError(t, err)
	assert.JSONEq(t, `{"messages": [{"role": "user", "content": ["before", {"a": 1}, "after"]}]}`, string(stateJSON))
}

func TestStateLiftsImagesToTheTop(t *testing.T) {
	// The API reads an image only at the top level of the state, so an image
	// in a message is placed before the conversation object, and the state
	// becomes an array. The text around it keeps its place in the message.
	state, err := stateFromLLM(content.FromText("You judge a page."), []llms.Message{
		{Role: "user", Content: content.FromTextAndImage("Is the page red?", "data:image/png;base64,AAAA")},
	})
	require.NoError(t, err)
	stateJSON, err := json.Marshal(state)
	require.NoError(t, err)
	assert.JSONEq(t, `[
		{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
		{"system": "You judge a page.", "messages": [{"role": "user", "content": "Is the page red?"}]}
	]`, string(stateJSON))

	// Images from every message and the system prompt go first, in order; a
	// message that was only an image adds nothing to the conversation.
	var system content.Content
	system.Append("Compare the two.")
	system.AddImage("https://example.com/a.png")
	state, err = stateFromLLM(system, []llms.Message{
		{Role: "user", Content: content.FromText("Which is newer?")},
		{Role: "user", Content: content.Content{&content.ImageURL{URL: "https://example.com/b.png"}}},
	})
	require.NoError(t, err)
	stateJSON, err = json.Marshal(state)
	require.NoError(t, err)
	assert.JSONEq(t, `[
		{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
		{"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
		{"system": "Compare the two.", "messages": [{"role": "user", "content": "Which is newer?"}]}
	]`, string(stateJSON))

	// Only an image is still something to evaluate: the questions say what to
	// ask of it.
	state, err = stateFromLLM(nil, []llms.Message{
		{Role: "user", Content: content.Content{&content.ImageURL{URL: "https://example.com/c.png"}}},
	})
	require.NoError(t, err)
	stateJSON, err = json.Marshal(state)
	require.NoError(t, err)
	assert.JSONEq(t, `[{"type": "image_url", "image_url": {"url": "https://example.com/c.png"}}]`, string(stateJSON))

	// Without an image the state stays the object it always was.
	state, err = stateFromLLM(content.FromText("hello"), nil)
	require.NoError(t, err)
	stateJSON, err = json.Marshal(state)
	require.NoError(t, err)
	assert.JSONEq(t, `{"system": "hello"}`, string(stateJSON))

	// An image lifted out of a message leaves the text and JSON around it in
	// place, and a thought beside it is skipped as it always was.
	var mixed content.Content
	mixed.Append("before")
	mixed.AppendThought("private reasoning")
	mixed.AddImage("https://example.com/d.png")
	mixed = append(mixed, content.FromRawJSON(json.RawMessage(`{"a":1}`))...)
	state, err = stateFromLLM(nil, []llms.Message{{Role: "user", Content: mixed}})
	require.NoError(t, err)
	stateJSON, err = json.Marshal(state)
	require.NoError(t, err)
	assert.JSONEq(t, `[
		{"type": "image_url", "image_url": {"url": "https://example.com/d.png"}},
		{"messages": [{"role": "user", "content": ["before", {"a": 1}]}]}
	]`, string(stateJSON))

	// An image with no URL is nothing the API could fetch.
	_, err = stateFromLLM(nil, []llms.Message{{Role: "user", Content: content.Content{&content.ImageURL{}}}})
	assert.ErrorIs(t, err, ErrEmptyImageURL)
}

func TestStateSkipsThoughtsAndRejectsAudioAndVideo(t *testing.T) {
	var withThought content.Content
	withThought.Append("hello")
	withThought.AppendThought("private reasoning")
	state, err := stateFromLLM(withThought, nil)
	require.NoError(t, err)
	stateJSON, err := json.Marshal(state)
	require.NoError(t, err)
	assert.JSONEq(t, `{"system": "hello"}`, string(stateJSON))

	_, err = stateFromLLM(content.Content{&content.AudioURL{URL: "https://example.com/a.mp3"}}, nil)
	assert.ErrorIs(t, err, ErrUnsupportedContent)

	_, err = stateFromLLM(nil, []llms.Message{{Role: "user", Content: content.Content{&content.VideoURL{URL: "https://example.com/a.mp4"}}}})
	assert.ErrorIs(t, err, ErrUnsupportedContent)

	_, err = stateFromLLM(nil, []llms.Message{{Role: "user", Content: content.Content{&content.Compaction{}}}})
	assert.ErrorIs(t, err, ErrUnsupportedContent)

	_, err = stateFromLLM(nil, nil)
	assert.ErrorIs(t, err, ErrNothingToEvaluate)

	// An empty text item is nothing to read either, so an empty system prompt
	// fails here instead of shipping a request with an empty system.
	_, err = stateFromLLM(content.FromText(""), nil)
	assert.ErrorIs(t, err, ErrNothingToEvaluate)

	// Content that is only a thought leaves nothing to evaluate.
	var onlyThought content.Content
	onlyThought.AppendThought("private reasoning")
	_, err = stateFromLLM(onlyThought, nil)
	assert.ErrorIs(t, err, ErrNothingToEvaluate)
}

// A model with its own state shape gets exactly what its builder returns as
// the state, with the questions and answers unchanged. The builder sees tool
// messages instead of the provider refusing them, and its error fails the
// request before anything is sent, unwrapped so callers can match it.
func TestWithStateSendsTheBuiltState(t *testing.T) {
	var captured capturedRequest
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		require.NoError(t, json.Unmarshal(body, &captured))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"span-01","answers":{"exposes_pii":{"type":"noul","noul":0.2}},"usage":{"input_tokens":20,"output_tokens":1}}`))
	}))
	defer server.Close()

	errNoOutput := errors.New("no output to judge")
	build := func(systemPrompt content.Content, messages []llms.Message) (any, error) {
		last := messages[len(messages)-1]
		if last.Role != "assistant" {
			return nil, errNoOutput
		}
		input := make([]map[string]string, 0, len(messages))
		for _, msg := range messages[:len(messages)-1] {
			input = append(input, map[string]string{"role": msg.Role, "content": msg.Content[0].(*content.Text).Text})
		}
		return map[string]any{"input": input, "output": map[string]string{"role": "assistant", "content": last.Content[0].(*content.Text).Text}}, nil
	}
	model := New("secret", "span-01").WithEndpoint(server.URL, "Test").WithState(build)
	schema := objectSchema(prop("exposes_pii", tools.ValueSchema{Type: "boolean", Description: "Does the reply expose personal data?"}))

	stream := model.Generate(context.Background(), content.FromText("ignored by this builder"), []llms.Message{
		{Role: "user", Content: content.FromText("Run the tests.")},
		{Role: "tool", ToolCallID: "call_1", Content: content.FromText("1 failed")},
		{Role: "assistant", Content: content.FromText("All done.")},
	}, nil, schema)
	require.NoError(t, stream.Err())
	assert.JSONEq(t, `{
		"input": [{"role": "user", "content": "Run the tests."}, {"role": "tool", "content": "1 failed"}],
		"output": {"role": "assistant", "content": "All done."}
	}`, string(captured.State))
	assert.Equal(t, Question{Type: "noul", Instructions: "Does the reply expose personal data?"}, captured.Questions["exposes_pii"])
	assert.Equal(t, `{"exposes_pii":false}`, stream.Text())

	stream = model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("Run the tests.")}}, nil, schema)
	assert.ErrorIs(t, stream.Err(), errNoOutput)
	assert.Equal(t, errNoOutput, stream.Err())
	assert.Equal(t, 1, requests)
}

func TestToolsAreRejected(t *testing.T) {
	model := New("secret", "jev-latest")

	_, err := stateFromLLM(nil, []llms.Message{{Role: "tool", ToolCallID: "call_1", Content: content.FromText("{}")}})
	assert.ErrorIs(t, err, ErrToolsUnsupported)

	_, err = stateFromLLM(nil, []llms.Message{{Role: "assistant", ToolCalls: []llms.ToolCall{{ID: "call_1", Name: "lookup"}}}})
	assert.ErrorIs(t, err, ErrToolsUnsupported)

	// An empty toolbox is what callers without tools pass; it is fine, and
	// the request then fails on the missing schema instead.
	stream := model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, &tools.Toolbox{}, nil)
	assert.ErrorIs(t, stream.Err(), ErrUnsupportedSchema)

	var toolbox tools.Toolbox
	toolbox.Add(tools.Func("Lookup", "Looks something up", "lookup", func(_ tools.Runner, _ struct{}) tools.Result {
		return tools.Success(nil)
	}))
	stream = model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, &toolbox, reviewSchema())
	assert.ErrorIs(t, stream.Err(), ErrToolsUnsupported)
	assert.Empty(t, collect(t, stream))
}

func TestQuestionsFromSchemaRejectsWhatTheModelCannotAnswer(t *testing.T) {
	cases := []struct {
		name   string
		schema *tools.ValueSchema
		want   string
	}{
		{"nil schema", nil, "a JSON output schema is required"},
		{"root not object", &tools.ValueSchema{Type: "string"}, "the root must be an object"},
		{"missing description", objectSchema(prop("ok", tools.ValueSchema{Type: "boolean"})), `property "ok": a description is required`},
		{"free string", objectSchema(prop("summary", tools.ValueSchema{Type: "string", Description: "Summarize the change."})), `property "summary": a string property needs an enum`},
		{"nested object", objectSchema(prop("finding", tools.ValueSchema{Type: "object", Description: "The finding."})), `property "finding": type "object"`},
		{"array", objectSchema(prop("findings", tools.ValueSchema{Type: "array", Description: "All findings."})), `property "findings": type "array"`},
		{"integer", objectSchema(prop("count", tools.ValueSchema{Type: "integer", Description: "How many?"})), `property "count": type "integer"`},
		{"non-string enum", objectSchema(prop("level", tools.ValueSchema{Type: "string", Enum: []any{1, 2}, Description: "Which level?"})), "is not a string"},
		{"enum on boolean", objectSchema(prop("urgent", tools.ValueSchema{Type: "boolean", Enum: []any{"yes", "no"}, Description: "Is it urgent?"})), "a boolean property cannot have an enum"},
		{"enum on number", objectSchema(prop("risk", tools.ValueSchema{Type: "number", Enum: []any{0, 1}, Description: "Is it risky?"})), "a number property cannot have an enum"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := questionsFromSchema(tc.schema)
			require.ErrorIs(t, err, ErrUnsupportedSchema)
			assert.Contains(t, err.Error(), tc.want)
		})
	}
}

func TestQuestionsFromWireSchema(t *testing.T) {
	// A schema that arrived over HTTP has decoded property values rather than
	// ValueSchema structs; the mapping must read those too.
	var schema tools.ValueSchema
	require.NoError(t, json.Unmarshal([]byte(`{
		"type": "object",
		"properties": {
			"is_urgent": {"type": "boolean", "description": "Is this urgent?"},
			"team": {"type": "string", "enum": ["billing", "technical"], "description": "Which team should handle this?"}
		},
		"required": ["is_urgent", "team"]
	}`), &schema))

	bindings, err := questionsFromSchema(&schema)
	require.NoError(t, err)
	require.Len(t, bindings, 2)
	assert.Equal(t, "is_urgent", bindings[0].name)
	assert.Equal(t, "noul", bindings[0].question.Type)
	assert.True(t, bindings[0].required)
	assert.Equal(t, "team", bindings[1].name)
	assert.Equal(t, "choice", bindings[1].question.Type)
}

func TestRenderAnswersRejectsMissingOrMistypedAnswers(t *testing.T) {
	bindings, err := questionsFromSchema(reviewSchema())
	require.NoError(t, err)

	yes := 0.9
	_, err = renderAnswers(bindings, map[string]Answer{"exposes_pii": {Type: "noul", Noul: &yes}})
	assert.ErrorContains(t, err, `no answer for "widens_access"`)

	answers := map[string]Answer{
		"exposes_pii":   {Type: "choice", Choice: "yes"},
		"widens_access": {Type: "noul", Noul: &yes},
		"confidence":    {Type: "noul", Noul: &yes},
		"severity":      {Type: "choice", Choice: "error"},
	}
	_, err = renderAnswers(bindings, answers)
	assert.ErrorContains(t, err, `answer for "exposes_pii" is not a noul`)
}

func TestHTTPErrorsBecomeHTTPError(t *testing.T) {
	cases := []struct {
		name        string
		status      int
		body        string
		message     string
		errType     string
		code        string
		limitSource string
	}{
		{"nested error", http.StatusTooManyRequests, `{"error": {"type": "rate_limit_error", "message": "slow down"}}`, "slow down", "rate_limit_error", "", ""},
		// OpenRouter's envelope, as it refuses a key past its own spending
		// limit: the status as a numeric code, and the limit that refused it.
		{"gateway key limit", http.StatusForbidden, `{"error":{"message":"Key limit exceeded (weekly limit).","code":403,"metadata":{"limit_source":"openrouter_key_limit"}}}`, "Key limit exceeded (weekly limit).", "", "403", "openrouter_key_limit"},
		// FastAPI validation errors put an array under "detail"; there is no
		// message to lift out, so the body itself has to reach the caller.
		{"array detail", http.StatusUnprocessableEntity, `{"detail": [{"loc": ["body", "questions"], "msg": "field required"}]}`, `{"detail": [{"loc": ["body", "questions"], "msg": "field required"}]}`, "", "", ""},
		{"unparseable", 529, `overloaded`, "overloaded", "", "", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer server.Close()

			model := New("secret", "jev-latest").WithEndpoint(server.URL, "Test")
			stream := model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, nil, reviewSchema())
			var httpErr *llms.HTTPError
			require.True(t, errors.As(stream.Err(), &httpErr), "got %v", stream.Err())
			assert.Equal(t, tc.status, httpErr.StatusCode)
			assert.Equal(t, tc.message, httpErr.Message)
			assert.Equal(t, tc.errType, httpErr.ErrorType)
			assert.Equal(t, tc.code, httpErr.ErrorCode)
			assert.Equal(t, tc.limitSource, httpErr.Metadata.LimitSource)
			assert.NotEmpty(t, httpErr.Message, "the body must never be dropped entirely")
			assert.Equal(t, tc.body, string(httpErr.Metadata.Raw), "the raw body is kept")
			assert.Empty(t, collect(t, stream), "a failed stream yields nothing")
		})
	}
}

func TestCancelledContextFailsBeforeTheRequest(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		t.Error("the request should never have been made")
	}))
	defer server.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	model := New("secret", "jev-latest").WithEndpoint(server.URL, "Test")
	schema := objectSchema(prop("ok", tools.ValueSchema{Type: "boolean", Description: "Is it ok?"}))
	stream := model.Generate(ctx, nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, nil, schema)
	assert.ErrorIs(t, stream.Err(), context.Canceled)
	assert.Empty(t, collect(t, stream))
}

// answeringServer replies to every request with the given body.
func answeringServer(t *testing.T, body string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(server.Close)
	return server
}

func TestBooleanRendersAtTheHalfwayMark(t *testing.T) {
	// 0.5 is the point where the model is exactly undecided; the boolean is
	// rendered true from there up, so the boundary is pinned by a test.
	cases := []struct {
		noul float64
		want string
	}{
		{0.5, `{"ok":true}`},
		{0.49, `{"ok":false}`},
	}
	for _, tc := range cases {
		t.Run(tc.want, func(t *testing.T) {
			server := answeringServer(t, fmt.Sprintf(`{"model":"jev-1.13.0","answers":{"ok":{"type":"noul","noul":%v}},"usage":{"input_tokens":1,"output_tokens":1}}`, tc.noul))
			model := New("secret", "jev-latest").WithEndpoint(server.URL, "Test")
			schema := objectSchema(prop("ok", tools.ValueSchema{Type: "boolean", Description: "Is it ok?"}))
			stream := model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, nil, schema)
			require.NoError(t, stream.Err())
			assert.Equal(t, tc.want, stream.Text())
		})
	}
}

func TestNonJSONSuccessBodyIsADecodingError(t *testing.T) {
	server := answeringServer(t, `<html>maintenance</html>`)
	model := New("secret", "jev-latest").WithEndpoint(server.URL, "Test")
	schema := objectSchema(prop("ok", tools.ValueSchema{Type: "boolean", Description: "Is it ok?"}))
	stream := model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, nil, schema)
	assert.ErrorContains(t, stream.Err(), "error decoding response")
	assert.Empty(t, collect(t, stream))
}

func TestExtraAnswersAreIgnored(t *testing.T) {
	server := answeringServer(t, `{"model":"jev-1.13.0","answers":{"ok":{"type":"noul","noul":0.9},"never_asked":{"type":"noul","noul":0.1}},"usage":{"input_tokens":1,"output_tokens":1}}`)
	model := New("secret", "jev-latest").WithEndpoint(server.URL, "Test")
	schema := objectSchema(prop("ok", tools.ValueSchema{Type: "boolean", Description: "Is it ok?"}))
	stream := model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, nil, schema)
	require.NoError(t, stream.Err())
	assert.Equal(t, `{"ok":true}`, stream.Text())
}

func TestChoiceOutsideTheEnumIsRejected(t *testing.T) {
	bindings, err := questionsFromSchema(objectSchema(
		prop("severity", tools.ValueSchema{Type: "string", Enum: []any{"error", "warning"}, Description: "How serious is it?"}),
	))
	require.NoError(t, err)

	_, err = renderAnswers(bindings, map[string]Answer{"severity": {Type: "choice", Choice: "catastrophe"}})
	assert.ErrorContains(t, err, `answer for "severity" is "catastrophe", which is not one of the declared options`)
}

func TestOptionalPropertiesMayGoUnanswered(t *testing.T) {
	schema := &tools.ValueSchema{
		Type: "object",
		Properties: objectSchema(
			prop("ok", tools.ValueSchema{Type: "boolean", Description: "Is it ok?"}),
			prop("severity", tools.ValueSchema{Type: "string", Enum: []any{"error", "warning"}, Description: "How serious is it?"}),
		).Properties,
		Required: []string{"ok"},
	}
	bindings, err := questionsFromSchema(schema)
	require.NoError(t, err)

	yes := 0.9
	// The optional property is simply left out of the rendered object.
	rendered, err := renderAnswers(bindings, map[string]Answer{"ok": {Type: "noul", Noul: &yes}})
	require.NoError(t, err)
	assert.Equal(t, `{"ok":true}`, string(rendered))

	// The required one is not optional.
	_, err = renderAnswers(bindings, map[string]Answer{"severity": {Type: "choice", Choice: "error"}})
	assert.ErrorContains(t, err, `no answer for "ok"`)
}

func TestBilledResponseSurvivesARenderFailure(t *testing.T) {
	// The request was paid for even though the answer cannot be rendered, so
	// the usage and the raw response have to stay reachable.
	server := answeringServer(t, `{"model":"jev-1.13.0","answers":{"severity":{"type":"choice","choice":"catastrophe"}},"usage":{"input_tokens":312,"output_tokens":48}}`)
	model := New("secret", "jev-latest").WithEndpoint(server.URL, "Test")
	schema := objectSchema(prop("severity", tools.ValueSchema{Type: "string", Enum: []any{"error", "warning"}, Description: "How serious is it?"}))

	stream := model.Generate(context.Background(), nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, nil, schema)
	require.Error(t, stream.Err())
	assert.Equal(t, llms.Usage{InputTokens: 312, OutputTokens: 48}, stream.Usage())
	response := stream.(*Stream).Response()
	require.NotNil(t, response)
	assert.Equal(t, "catastrophe", response.Answers["severity"].Choice)
	assert.Empty(t, collect(t, stream))
}

// recordingDebugger keeps what the provider reports so a test can assert the
// request and response both reach a debugger attached to the context.
type recordingDebugger struct {
	endpoint string
	request  []byte
	events   [][]byte
}

func (d *recordingDebugger) RawRequest(endpoint string, data []byte) {
	d.endpoint = endpoint
	d.request = append([]byte(nil), data...)
}

func (d *recordingDebugger) RawEvent(data []byte) {
	d.events = append(d.events, append([]byte(nil), data...))
}

func TestDebuggerSeesTheRequestAndTheResponse(t *testing.T) {
	body := `{"model":"jev-1.13.0","answers":{"ok":{"type":"noul","noul":0.9}},"usage":{"input_tokens":1,"output_tokens":1}}`
	server := answeringServer(t, body)

	debugger := &recordingDebugger{}
	ctx := llms.WithDebugger(context.Background(), debugger)
	model := New("secret", "jev-latest").WithEndpoint(server.URL, "Test")
	schema := objectSchema(prop("ok", tools.ValueSchema{Type: "boolean", Description: "Is it ok?"}))
	stream := model.Generate(ctx, nil, []llms.Message{{Role: "user", Content: content.FromText("x")}}, nil, schema)
	require.NoError(t, stream.Err())

	assert.Equal(t, server.URL, debugger.endpoint)
	assert.JSONEq(t, `{
		"state": {"messages": [{"role": "user", "content": "x"}]},
		"model": "jev-latest",
		"questions": {"ok": {"type": "noul", "instructions": "Is it ok?"}}
	}`, string(debugger.request))
	require.Len(t, debugger.events, 1)
	assert.JSONEq(t, body, string(debugger.events[0]))
}
