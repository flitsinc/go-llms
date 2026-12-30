package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
)

type ResponsesAPI struct {
	responsesConfig

	accessToken string
	endpoint    string
	company     string
	httpClient  *http.Client

	previousResponseID string
}

func NewResponsesAPI(accessToken, model string) *ResponsesAPI {
	return &ResponsesAPI{
		responsesConfig: newResponsesConfig(model),
		accessToken:     accessToken,
		endpoint:        "https://api.openai.com/v1/responses",
		company:         "OpenAI",
	}
}

// WithEndpoint sets the endpoint (and company name) so OpenAI-compatible API
// endpoints can be used.
func (m *ResponsesAPI) WithEndpoint(endpoint, company string) *ResponsesAPI {
	m.endpoint = endpoint
	m.company = company
	return m
}

// WithCustomPayloadValue sets a key-value pair in the request payload, for
// endpoint-specific parameters no other method covers, such as OpenRouter's
// "provider" routing object. It replaces any field set from the
// configuration, model and input included, except "tools" and "tool_choice",
// which a request with tools writes after it. Fields the transport adds win
// when it adds them: "stream" always, "previous_response_id" when a previous
// response is set, and "prompt_cache_retention" when a message asks for a
// long cache without [ResponsesAPI.WithPromptCacheBreakpoints].
func (m *ResponsesAPI) WithCustomPayloadValue(key string, value any) *ResponsesAPI {
	m.setCustomPayloadValue(key, value)
	return m
}

func (m *ResponsesAPI) WithMaxOutputTokens(maxOutputTokens int) *ResponsesAPI {
	m.maxOutputTokens = maxOutputTokens
	return m
}

// WithContextCompaction enables server-side context compaction (see
// [ContextCompaction]).
func (m *ResponsesAPI) WithContextCompaction(c ContextCompaction) *ResponsesAPI {
	m.compaction = &c
	return m
}

func (m *ResponsesAPI) WithThinking(effort Effort) *ResponsesAPI {
	m.reasoningEffort = effort
	return m
}

func (m *ResponsesAPI) WithTemperature(temperature float64) *ResponsesAPI {
	m.temperature = temperature
	return m
}

func (m *ResponsesAPI) WithTool(tool ResponseTool) *ResponsesAPI {
	m.specialTools = append(m.specialTools, tool)
	return m
}

func (m *ResponsesAPI) WithTopP(topP float64) *ResponsesAPI {
	m.topP = &topP
	return m
}

func (m *ResponsesAPI) WithTopLogprobs(topLogprobs int) *ResponsesAPI {
	m.topLogprobs = topLogprobs
	return m
}

func (m *ResponsesAPI) WithParallelToolCalls(parallel bool) *ResponsesAPI {
	m.parallelToolCalls = parallel
	return m
}

// WithStrictTools controls whether toolbox function tools are sent with
// strict: true and OpenAI strict-mode schema padding (default true, unlike
// ChatCompletionsAPI.WithStrictTools which opts in from a default of false).
// Tools added directly via WithTool keep whatever Strict value the caller set.
// Non-OpenAI models served through OpenAI-compatible Responses endpoints (such
// as Meta Muse on Vertex AI) honor strict: false so open object schemas (e.g.
// additionalProperties: true) are accepted without strict padding.
func (m *ResponsesAPI) WithStrictTools(strict bool) *ResponsesAPI {
	m.strictTools = strict
	return m
}

// WithEncryptedReasoningOnly restricts reasoning replay to thoughts carrying
// encrypted content from this endpoint. Any reasoning thought without
// replayable encrypted content is omitted, and sibling item IDs on that
// assistant message (OutputMessage.ID, FunctionCall.ID, CustomToolCall.ID) are
// cleared alongside bare ImageGenerationCall references. Use this for
// stateless Responses endpoints that have no server-side item store (such as
// Vertex AI Model Garden) and reject ID-only reasoning replay with 400.
func (m *ResponsesAPI) WithEncryptedReasoningOnly() *ResponsesAPI {
	m.encryptedReasoningOnly = true
	return m
}

func (m *ResponsesAPI) WithServiceTier(tier string) *ResponsesAPI {
	m.serviceTier = tier
	return m
}

func (m *ResponsesAPI) WithStore(store bool) *ResponsesAPI {
	m.store = store
	return m
}

func (m *ResponsesAPI) WithTruncation(truncation string) *ResponsesAPI {
	m.truncation = truncation
	return m
}

func (m *ResponsesAPI) WithUser(user string) *ResponsesAPI {
	m.user = user
	return m
}

func (m *ResponsesAPI) WithMetadata(metadata map[string]string) *ResponsesAPI {
	m.metadata = metadata
	return m
}

func (m *ResponsesAPI) WithPreviousResponseID(id string) *ResponsesAPI {
	m.previousResponseID = id
	return m
}

func (m *ResponsesAPI) WithPromptCacheKey(key string) *ResponsesAPI {
	m.promptCacheKey = key
	return m
}

// WithPromptCacheBreakpoints sends each content.CacheHint as an OpenAI prompt
// cache breakpoint on the text, image or file block before it, so the prefix
// up to the hint is cached even when what follows differs between requests. A
// "long" hint asks for a 12-hour cache and replaces prompt_cache_retention.
//
// OpenAI looks a prefix up only where a breakpoint ends it. Its own (the
// request stays in implicit mode) sits at the end of the latest user message
// or tool response, and the system prompt's only boundary is its end. So a
// system prompt that ends in per-conversation text (a shared part, a hint,
// then this request's details) shares nothing across conversations without
// the hint's breakpoint. Chat Completions through OpenRouter gets the same
// breakpoints from cache_control (see openrouter.WithCacheControlPromptHints);
// OpenRouter's Responses endpoint does not translate it (verified live
// 2026-12-03).
//
// The system prompt always goes in a system input item, because top-level
// instructions cannot carry a breakpoint and, from GPT-6.2 on, are rendered
// after the input and never cached. A request keeps at most
// maxPromptCacheBreakpoints (see limitPromptCacheBreakpoints). A hint in a
// tool result or an assistant message marks nothing: OpenAI's own breakpoint
// covers the latest tool response.
//
// Only GPT-5.6 and newer accept breakpoints; older models refuse the request
// with "prompt_cache_breakpoint is not supported on this model".
// https://developers.openai.com/api/docs/guides/prompt-caching
func (m *ResponsesAPI) WithPromptCacheBreakpoints() *ResponsesAPI {
	m.promptCacheBreakpoints = true
	return m
}

func (m *ResponsesAPI) WithVerbosity(verbosity Verbosity) *ResponsesAPI {
	m.verbosity = verbosity
	return m
}

func (m *ResponsesAPI) SetHTTPClient(client *http.Client) {
	m.httpClient = client
}

func (m *ResponsesAPI) Company() string {
	return m.company
}

func (m *ResponsesAPI) Model() string {
	return m.model
}

func (m *ResponsesAPI) Generate(
	ctx context.Context,
	systemPrompt content.Content,
	messages []llms.Message,
	toolbox *tools.Toolbox,
	jsonOutputSchema *tools.ValueSchema,
) llms.ProviderStream {
	debugger := llms.GetDebugger(ctx)

	if err := llms.CheckImageLimits(m.company, m.model, imageLimits(m.endpoint, m.imageLimitOverrides), messages); err != nil {
		return newResponsesStreamError(err)
	}

	conversion := m.newInputConversion(messages, m.endpoint)
	instructions, input, err := conversion.systemPromptInput(systemPrompt)
	if err != nil {
		return newResponsesStreamError(fmt.Errorf("responses: failed to convert system message: %w", err))
	}
	msgInputs, err := conversion.convertMessages(messages)
	if err != nil {
		return newResponsesStreamError(fmt.Errorf("responses: %w", err))
	}
	input = append(input, msgInputs...)
	limitPromptCacheBreakpoints(input)

	payload, err := m.buildResponsesPayload(input, instructions, toolbox, jsonOutputSchema)
	if err != nil {
		return newResponsesStreamError(err)
	}
	payload["stream"] = true
	if m.previousResponseID != "" {
		payload["previous_response_id"] = m.previousResponseID
	}

	// Enable extended prompt caching (24h) when any content contains a "long"
	// cache hint. Breakpoints carry their own lifetime instead.
	if !m.promptCacheBreakpoints && hasLongCacheHint(systemPrompt, messages) {
		payload["prompt_cache_retention"] = "24h"
	}

	jsonData, err := json.Marshal(payload)
	if err != nil {
		return newResponsesStreamError(fmt.Errorf("error encoding JSON: %w", err))
	}

	if debugger != nil {
		debugger.RawRequest(m.endpoint, jsonData)
	}

	req, err := http.NewRequestWithContext(ctx, "POST", m.endpoint, bytes.NewReader(jsonData))
	if err != nil {
		return newResponsesStreamError(fmt.Errorf("error creating request: %w", err))
	}
	if m.accessToken != "" {
		req.Header.Set("Authorization", fmt.Sprintf("Bearer %s", m.accessToken))
	}
	req.Header.Set("Content-Type", "application/json")

	client := m.httpClient
	if client == nil {
		client = http.DefaultClient
	}

	resp, err := client.Do(req)
	if err != nil {
		return newResponsesStreamError(fmt.Errorf("error making request: %w", err))
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		bodyBytes, readErr := io.ReadAll(resp.Body)

		if readErr == nil && len(bodyBytes) > 0 {
			if httpErr, ok := parseHTTPError(resp, bodyBytes); ok {
				return newResponsesStreamError(httpErr)
			}
		}
		return newResponsesStreamError(&llms.HTTPError{
			StatusCode: resp.StatusCode,
			Status:     resp.Status,
		})
	}

	return &ResponsesStream{
		responsesEventProcessor: responsesEventProcessor{
			debugger:          debugger,
			lastThought:       &content.Thought{},
			reasoningEndpoint: reasoningEndpoint(m.endpoint),
		},
		ctx:    ctx,
		model:  m.model,
		stream: resp.Body,
	}
}

type ResponsesStream struct {
	responsesEventProcessor // shared event processing state
	ctx                     context.Context
	model                   string
	stream                  io.Reader
}

var (
	_ llms.SearchStream                   = (*ResponsesStream)(nil)
	_ llms.CompactionStream               = (*ResponsesStream)(nil)
	_ llms.ToolArgumentFinalizationStream = (*ResponsesStream)(nil)
)

func newResponsesStreamError(err error) *ResponsesStream {
	return &ResponsesStream{responsesEventProcessor: responsesEventProcessor{err: err}}
}

func (s *ResponsesStream) Err() error {
	return s.err
}

func (s *ResponsesStream) Message() llms.Message {
	return s.message
}

func (s *ResponsesStream) Text() string {
	return s.lastText
}

func (s *ResponsesStream) Audio() (string, string) { return "", "" }
func (s *ResponsesStream) Image() (string, string) {
	return s.lastImage.URL, s.lastImage.MIME
}

func (s *ResponsesStream) ToolCall() llms.ToolCall {
	if len(s.message.ToolCalls) == 0 {
		return llms.ToolCall{}
	}
	return s.message.ToolCalls[len(s.message.ToolCalls)-1]
}

// ToolArgumentFinalization returns the independent provider-final argument
// snapshot for the active function call, when the protocol expects one.
func (s *ResponsesStream) ToolArgumentFinalization() (json.RawMessage, bool) {
	if s.argumentFinalization == nil {
		return nil, false
	}
	return s.argumentFinalization.arguments, true
}

func (s *ResponsesStream) Thought() content.Thought {
	if s.lastThought != nil {
		return *s.lastThought
	}
	return content.Thought{}
}

// Search returns the most recently completed provider-run search (web_search / x_search),
// read by the turn loop when it sees StreamStatusSearch.
func (s *ResponsesStream) Search() llms.SearchActivity {
	return s.lastSearch
}

func (s *ResponsesStream) Usage() llms.Usage {
	return s.usage.llmsUsage()
}

func (s *ResponsesStream) Iter() func(yield func(llms.StreamStatus) bool) {
	if s.err != nil {
		return func(yield func(llms.StreamStatus) bool) {}
	}
	reader := bufio.NewReader(s.stream)

	return func(yield func(llms.StreamStatus) bool) {
		defer func() {
			// Drain successful responses for connection reuse. A failed stream
			// may stay open after its terminal event, so close it without waiting for EOF.
			if s.err == nil {
				_, _ = io.Copy(io.Discard, s.stream)
			}
			if body, ok := s.stream.(io.Closer); ok {
				_ = body.Close()
			}
		}()
		for {
			select {
			case <-s.ctx.Done():
				s.err = s.ctx.Err()
				return
			default:
			}

			// Read a full logical line using ReadLine to support very long lines
			var lineBuilder strings.Builder
			for {
				part, isPrefix, err := reader.ReadLine()
				if err != nil {
					if err == io.EOF {
						// If we have accumulated partial data, process it before returning
						if lineBuilder.Len() == 0 {
							return
						}
						break
					}
					s.err = fmt.Errorf("error reading stream: %w", err)
					return
				}
				lineBuilder.Write(part)
				if !isPrefix {
					break
				}
			}

			rawLine := lineBuilder.String()
			line, ok := strings.CutPrefix(rawLine, "data: ")
			if !ok {
				continue
			}
			if line == "[DONE]" {
				if s.activeToolCall != nil {
					if !yield(llms.StreamStatusToolCallReady) {
						return
					}
					s.activeToolCall = nil
				}
				continue
			}

			if s.debugger != nil && strings.TrimSpace(line) != "" {
				s.debugger.RawEvent([]byte(line))
			}

			var event ResponseStreamEvent
			if err := json.Unmarshal([]byte(line), &event); err != nil {
				s.err = fmt.Errorf("error unmarshalling chunk: %w", err)
				return
			}

			if s.processEvent(event, []byte(line), yield) {
				return
			}
		}
	}
}
