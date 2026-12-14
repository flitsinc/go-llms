package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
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
		responsesConfig: responsesConfig{
			model:             model,
			temperature:       1.0,
			parallelToolCalls: true,
			store:             true,
			strictTools:       true,
			truncation:        "disabled",
		},
		accessToken: accessToken,
		endpoint:    "https://api.openai.com/v1/responses",
		company:     "OpenAI",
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

// WithStrictTools controls whether function tools are sent with strict: true
// and OpenAI strict-mode schema padding (default true, unlike
// ChatCompletionsAPI.WithStrictTools which opts in from a default of false).
// Non-OpenAI models served through OpenAI-compatible Responses endpoints (such
// as Meta Muse on Vertex AI) honor strict: false so open object schemas (e.g.
// additionalProperties: true) are accepted without strict padding.
func (m *ResponsesAPI) WithStrictTools(strict bool) *ResponsesAPI {
	m.strictTools = strict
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
	msgInputs, err := convertMessagesToInput(messages, conversion)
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
		defer io.Copy(io.Discard, s.stream)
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

// Thought metadata that records where a Responses reasoning item's encrypted
// content came from. The content is opaque to everyone but the endpoint that
// produced it: replayed elsewhere (OpenAI reasoning sent to xAI, or to
// Anthropic as redacted thinking) it fails the request.
const (
	// reasoningFormatKey names the content's format. Chat Completions
	// replays it as the reasoning_details "format", which lets OpenRouter
	// drop reasoning its upstream cannot read.
	reasoningFormatKey = "openai:reasoning_format"
	// responsesReasoningFormat is the format of Responses API reasoning
	// content, under the name OpenRouter uses for it.
	responsesReasoningFormat = "openai-responses-v1"
	// reasoningEndpointKey names the endpoint that produced the content, as
	// returned by reasoningEndpoint.
	reasoningEndpointKey = "openai:reasoning_endpoint"
)

// reasoningEndpoint identifies a Responses endpoint for reasoningEndpointKey:
// its host, such as "api.openai.com" (for both the HTTP and the WebSocket
// endpoint) or "api.x.ai".
func reasoningEndpoint(endpoint string) string {
	u, err := url.Parse(endpoint)
	if err != nil {
		return ""
	}
	return u.Host
}

// inputConversion holds what converting one message of a conversation needs
// to know beyond the message itself.
type inputConversion struct {
	// customCallIDs marks tool-call IDs whose calls were custom_tool_call
	// items, so their results serialize as custom_tool_call_output. A
	// tool-result message alone cannot tell which protocol its call used.
	customCallIDs map[string]bool
	// reasoningEndpoint identifies the endpoint the request goes to (see
	// reasoningEndpoint). Reasoning content replays only to the endpoint
	// that produced it.
	reasoningEndpoint string
	// cacheBreakpoints sends cache hints as prompt cache breakpoints (see
	// ResponsesAPI.WithPromptCacheBreakpoints).
	cacheBreakpoints bool
	// stateless is true when the request sends store: false. On a stateless
	// endpoint the server keeps no reasoning items to resolve by ID, so a
	// thought whose encrypted content cannot be replayed to this endpoint is
	// omitted rather than sent as a bare ID reference.
	stateless bool
}

// newInputConversion prepares the conversion of a request's system prompt and
// messages to endpoint under this configuration.
func (c *responsesConfig) newInputConversion(messages []llms.Message, endpoint string) inputConversion {
	conversion := newInputConversion(messages, endpoint)
	conversion.cacheBreakpoints = c.promptCacheBreakpoints
	conversion.stateless = !c.store
	return conversion
}

// systemPromptInput places a system prompt: a single text in top-level
// instructions, anything else in a leading system input item. With cache
// breakpoints it always takes the item, because instructions cannot carry a
// breakpoint and, from GPT-6.2 on, are rendered after the input and never
// cached.
func (conversion inputConversion) systemPromptInput(systemPrompt content.Content) (string, []ResponseInput, error) {
	if text, ok := systemPrompt.AsString(); ok && !conversion.cacheBreakpoints {
		return text, nil, nil
	}
	items, err := convertMessageToInput(llms.Message{Role: "system", Content: systemPrompt}, conversion)
	return "", items, err
}

// newInputConversion prepares the conversion of messages for a request to
// endpoint. Callers build it once per message list.
func newInputConversion(messages []llms.Message, endpoint string) inputConversion {
	conversion := inputConversion{reasoningEndpoint: reasoningEndpoint(endpoint)}
	for _, msg := range messages {
		for _, tc := range msg.ToolCalls {
			if tc.Metadata["openai:item_type"] == "custom_tool_call" {
				if conversion.customCallIDs == nil {
					conversion.customCallIDs = map[string]bool{}
				}
				conversion.customCallIDs[tc.ID] = true
			}
		}
	}
	return conversion
}

// replaysEncrypted reports whether a thought's encrypted content goes to this
// request's endpoint: only when the thought records that the same endpoint
// produced it. Content from elsewhere, or without that record (a consumer
// that dropped the metadata), stays behind and the thought replays by ID.
func (c inputConversion) replaysEncrypted(t *content.Thought) bool {
	return t.Encrypted != "" && c.reasoningEndpoint != "" && t.Metadata[reasoningEndpointKey] == c.reasoningEndpoint
}

// convertMessageToInput converts a single llms.Message to ResponseInput items
// using the same path as convertMessagesToInput.
func convertMessageToInput(msg llms.Message, conversion inputConversion) ([]ResponseInput, error) {
	return convertMessagesToInput([]llms.Message{msg}, conversion)
}

// convertNonToolMessageToInput converts a non-tool llms.Message to
// ResponseInput items. The zero inputConversion is valid when the conversation
// cannot contain custom tool calls or reasoning to replay.
func convertNonToolMessageToInput(msg llms.Message, conversion inputConversion) ([]ResponseInput, error) {
	var items []ResponseInput

	switch msg.Role {
	case "user", "system", "developer":
		content, err := conversion.inputContent(msg.Content)
		if err != nil {
			return nil, err
		}
		items = append(items, InputMessage{
			Type:    "message",
			Role:    msg.Role,
			Content: content, // can be empty slice
		})
		return items, nil

	case "assistant":
		seenReasoningIDs := map[string]bool{}
		var pendingOutParts []OutputContent
		firstOutputMessage := true
		phase := msg.Metadata["openai:phase"]

		flushOutput := func() {
			if len(pendingOutParts) == 0 {
				return
			}
			msgID := ""
			if firstOutputMessage {
				msgID = msg.ID
				firstOutputMessage = false
			}
			items = append(items, OutputMessage{Type: "message", ID: msgID, Role: "assistant", Content: pendingOutParts, Phase: phase})
			pendingOutParts = nil
		}

		for _, item := range msg.Content {
			switch v := item.(type) {
			case *content.Text:
				pendingOutParts = append(pendingOutParts, OutputText{Type: "output_text", Text: v.Text})
			case *content.JSON:
				pendingOutParts = append(pendingOutParts, OutputText{Type: "output_text", Text: string(v.Data)})
			case *content.ImageURL:
				if itemID := v.Metadata["openai:item_id"]; itemID != "" {
					flushOutput()
					items = append(items, ImageGenerationCall{Type: "image_generation_call", ID: itemID})
				}
			case *content.Thought:
				if v.ID == "" || seenReasoningIDs[v.ID] {
					continue
				}
				replaysEncrypted := conversion.replaysEncrypted(v)
				// On a stateless request (store: false) no server-side item
				// exists to resolve a bare reasoning ID, and stateless
				// Responses endpoints such as Vertex Meta Muse Ember reject a
				// reasoning item without encrypted_content with 400
				// invalid_reasoning_replay. Drop thoughts whose encrypted
				// content cannot be replayed to this endpoint so switching
				// routes mid-conversation does not fail on old thoughts.
				if conversion.stateless && !replaysEncrypted {
					continue
				}
				flushOutput()
				// Encrypted content carries the reasoning itself, so OpenAI
				// need not find the item in the organization that stored it.
				// The ID still goes along: OpenAI checks it against the
				// content, and refuses a stored message replayed by ID without
				// the reasoning item that preceded it. Content from another
				// endpoint is left out (see replaysEncrypted), as is the
				// content of thoughts recorded before it was requested, which
				// replay by ID and so resolve only in the storing
				// organization. A thought without an ID did not come from the
				// Responses API (Anthropic's redacted thinking also carries
				// Encrypted) and is skipped above.
				reasoning := Reasoning{Type: "reasoning", ID: v.ID, Summary: []ReasoningSummary{}}
				if replaysEncrypted {
					reasoning.EncryptedContent = v.Encrypted
				}
				if v.Text != "" {
					reasoning.Summary = append(reasoning.Summary, ReasoningSummary{Type: "summary_text", Text: v.Text})
				}
				items = append(items, reasoning)
				seenReasoningIDs[v.ID] = true
			case *content.Compaction:
				if v.Provider != content.CompactionProviderOpenAI {
					return nil, fmt.Errorf("openai responses: cannot replay %q compaction: %w", v.Provider, content.ErrForeignCompaction)
				}
				flushOutput()
				items = append(items, CompactionItem{Type: "compaction", ID: v.ID, EncryptedContent: v.Encrypted})
			case *content.CacheHint:
				// Cache hints are input-only markers; ignore when replaying assistant output.
			default:
				return nil, fmt.Errorf("openai responses: unsupported assistant content item type %T", item)
			}
		}

		flushOutput()

		for _, tc := range msg.ToolCalls {
			itemType := tc.Metadata["openai:item_type"]
			if itemType == "custom" {
				return nil, fmt.Errorf("openai responses: replaying Chat Completions custom tool call %q is unsupported", tc.ID)
			}
			itemID := ""
			if itemType == "function_call" || itemType == "custom_tool_call" {
				itemID = tc.Metadata["openai:item_id"]
				if itemID == "" {
					return nil, fmt.Errorf("Responses API tool call %q is missing openai:item_id metadata for replay", tc.ID)
				}
			}

			// Native Responses API output items must retain their original item
			// IDs. Tool calls from Chat Completions or another provider have no
			// Responses item identity, so leave ID empty and let the Responses API
			// treat them as newly supplied history items. call_id still links each
			// call to its function_call_output.
			var toolItem ResponseInput
			switch itemType {
			case "custom_tool_call":
				toolItem = CustomToolCall{Type: "custom_tool_call", ID: itemID, Name: tc.Name, Input: string(tc.Arguments), CallID: tc.ID}
			default:
				toolItem = FunctionCall{Type: "function_call", ID: itemID, Name: tc.Name, Arguments: string(tc.Arguments), CallID: tc.ID}
			}
			items = append(items, toolItem)
		}

		return items, nil
	}

	return nil, fmt.Errorf("unsupported role %q", msg.Role)
}

// convertToolMessageToInput converts a single tool result into its
// function_call_output / custom_tool_call_output item and any secondary
// content (such as a screenshot image) as a separate user InputMessage. The
// caller decides where the user message goes: convertMessagesToInput holds it
// until the end of the tool batch so providers that reject interleaved user
// messages inside a parallel tool batch (such as Vertex Meta Muse Ember) see
// all tool outputs together first.
func convertToolMessageToInput(msg llms.Message, conversion inputConversion) (ResponseInput, *InputMessage, error) {
	var outputStr string
	var outputIsJSON bool
	if len(msg.Content) > 0 {
		switch v := msg.Content[0].(type) {
		case *content.Text:
			outputStr = v.Text
		case *content.JSON:
			outputStr = string(v.Data)
			outputIsJSON = true
		}
	}
	if msg.IsError {
		outputStr = errorWrappedToolOutput(outputStr, outputIsJSON)
	}

	var extra *InputMessage
	if len(msg.Content) > 1 {
		secondaryContent, err := conversion.inputContent(msg.Content[1:])
		if err != nil {
			return nil, nil, err
		}
		if len(secondaryContent) > 0 {
			extra = &InputMessage{
				Type:    "message",
				Role:    "user",
				Content: secondaryContent,
			}
		}
	}

	if conversion.customCallIDs[msg.ToolCallID] {
		return CustomToolCallOutput{
			Type:   "custom_tool_call_output",
			CallID: msg.ToolCallID,
			Output: outputStr,
		}, extra, nil
	}
	return FunctionCallOutput{
		Type:   "function_call_output",
		CallID: msg.ToolCallID,
		Output: outputStr,
	}, extra, nil
}

// convertMessagesToInput converts a conversation's messages to ResponseInput
// items, keeping each parallel tool batch's outputs contiguous before flushing
// any secondary user messages (such as tool-result images). Mirrors
// chatMessagesFromLLM for the Chat Completions API (ISS-2164).
func convertMessagesToInput(messages []llms.Message, conversion inputConversion) ([]ResponseInput, error) {
	var items []ResponseInput
	var held []ResponseInput
	for _, msg := range messages {
		if msg.Role == "tool" {
			output, extra, err := convertToolMessageToInput(msg, conversion)
			if err != nil {
				return nil, fmt.Errorf("failed to convert message role=%s: %w", msg.Role, err)
			}
			items = append(items, output)
			if extra != nil {
				held = append(held, *extra)
			}
			continue
		}
		converted, err := convertNonToolMessageToInput(msg, conversion)
		if err != nil {
			return nil, fmt.Errorf("failed to convert message role=%s: %w", msg.Role, err)
		}
		if len(converted) == 0 {
			continue
		}
		items = append(items, held...)
		held = nil
		items = append(items, converted...)
	}
	return append(items, held...), nil
}

// inputContent converts content.Content to InputContent array. With
// cacheBreakpoints, a cache hint becomes a prompt cache breakpoint on the
// block before it; otherwise hints are dropped.
func (conversion inputConversion) inputContent(c content.Content) ([]InputContent, error) {
	var inputContent []InputContent

	for _, item := range c {
		switch v := item.(type) {
		case *content.Text:
			inputContent = append(inputContent, InputText{
				Type: "input_text",
				Text: v.Text,
			})
		case *content.ImageURL:
			inputContent = append(inputContent, InputImage{
				Type:     "input_image",
				ImageURL: v.URL,
				Detail:   "auto",
			})
		case *content.DocumentURL:
			file := InputFile{Type: "input_file", Filename: documentFilename(v)}
			if strings.HasPrefix(v.URL, "data:") {
				file.FileData = v.URL
			} else {
				file.FileURL = v.URL
			}
			inputContent = append(inputContent, file)
		case *content.JSON:
			inputContent = append(inputContent, InputText{
				Type: "input_text",
				Text: string(v.Data),
			})
		case *content.Thought:
			// Skip thoughts in input
		case *content.CacheHint:
			if conversion.cacheBreakpoints && len(inputContent) > 0 {
				last := len(inputContent) - 1
				inputContent[last] = withPromptCacheBreakpoint(inputContent[last], v)
			}
		default:
			return nil, fmt.Errorf("openai responses: unsupported content item type %T", item)
		}
	}

	return inputContent, nil
}

// newPromptCacheBreakpoint is the breakpoint for hint.
func newPromptCacheBreakpoint(hint *content.CacheHint) *PromptCacheBreakpoint {
	breakpoint := &PromptCacheBreakpoint{Mode: promptCacheBreakpointExplicit}
	if hint.Duration == "long" {
		breakpoint.TTL = promptCacheBreakpointLongTTL
	}
	return breakpoint
}

// withPromptCacheBreakpoint returns block with a breakpoint for hint, or block
// unchanged when its type takes none.
func withPromptCacheBreakpoint(block InputContent, hint *content.CacheHint) InputContent {
	if b, ok := block.(breakpointBlock); ok {
		return b.withPromptCacheBreakpoint(newPromptCacheBreakpoint(hint))
	}
	return block
}

// maxPromptCacheBreakpoints is how many explicit breakpoints one request
// keeps. OpenAI writes at most four cache entries per request and its own
// breakpoint (at the end of the latest user message or tool response) takes
// one; past that it skips the earliest breakpoints (verified live 2026-12-03:
// with five, the first two wrote nothing).
const maxPromptCacheBreakpoints = 3

// limitPromptCacheBreakpoints keeps the first breakpoint in input and the last
// maxPromptCacheBreakpoints-1, and clears the rest. The first usually ends the
// system prompt that other conversations share, the last ones the
// conversation so far; left to OpenAI, the first would be skipped.
func limitPromptCacheBreakpoints(input []ResponseInput) {
	type position struct{ item, block int }
	var marked []position
	for i, item := range input {
		msg, ok := item.(InputMessage)
		if !ok {
			continue
		}
		for j, block := range msg.Content {
			if b, ok := block.(breakpointBlock); ok && b.promptCacheBreakpoint() != nil {
				marked = append(marked, position{i, j})
			}
		}
	}
	if len(marked) <= maxPromptCacheBreakpoints {
		return
	}
	for _, p := range marked[1 : len(marked)-(maxPromptCacheBreakpoints-1)] {
		// The content may be shared with a cloned system prompt input that
		// a later request reuses, so it is copied before the change.
		msg := input[p.item].(InputMessage)
		msg.Content = slices.Clone(msg.Content)
		msg.Content[p.block] = msg.Content[p.block].(breakpointBlock).withPromptCacheBreakpoint(nil)
		input[p.item] = msg
	}
}
