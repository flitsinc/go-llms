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
// cache breakpoint on the text or image block before it, so the prefix up to
// the hint is cached even when what follows differs between requests. A
// "long" hint asks for a 12-hour cache and replaces prompt_cache_retention.
//
// OpenAI reads the cache only at breakpoints. Without them it places one at
// the end of the leading system and developer messages, so a system prompt
// whose last part varies per conversation (a shared part, a hint, then
// per-request text) never shares its cache. Chat Completions through
// OpenRouter gets the same effect from cache_control (see
// openrouter.WithCacheControlPromptHints), but OpenRouter's Responses endpoint
// does not translate block cache_control (verified live 2026-12-03).
//
// Only GPT-5.6 and newer accept breakpoints; older models refuse the request
// with "prompt_cache_breakpoint is not supported on this model". A hint
// after any other block (a file, or none) sends no breakpoint. A system
// prompt with a hint goes in a system input item, because OpenAI refuses a
// breakpoint in top-level instructions.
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

	// Build the input array
	var input []ResponseInput

	// Handle system prompt
	var instructions string

	// Check if system prompt is a single text item
	if text, ok := systemPrompt.AsString(); ok {
		// Single text item - use instructions field
		instructions = text
	} else {
		// Multiple items or non-text content - add as system message
		systemMsg := llms.Message{
			Role:    "system",
			Content: systemPrompt,
		}
		systemInputs, err := convertMessageToInput(systemMsg, inputConversion{cacheBreakpoints: m.promptCacheBreakpoints})
		if err != nil {
			return newResponsesStreamError(fmt.Errorf("responses: failed to convert system message: %w", err))
		}
		input = append(input, systemInputs...)
	}

	// Convert messages to input items
	conversion := newInputConversion(messages, m.endpoint)
	conversion.cacheBreakpoints = m.promptCacheBreakpoints
	for _, msg := range messages {
		msgInputs, err := convertMessageToInput(msg, conversion)
		if err != nil {
			return newResponsesStreamError(fmt.Errorf("responses: failed to convert message role=%s: %w", msg.Role, err))
		}
		input = append(input, msgInputs...)
	}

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

// convertMessageToInput converts an llms.Message to ResponseInput items. The
// zero inputConversion is valid when the conversation cannot contain custom
// tool calls or reasoning to replay.
func convertMessageToInput(msg llms.Message, conversion inputConversion) ([]ResponseInput, error) {
	var items []ResponseInput

	switch msg.Role {
	case "user", "system", "developer":
		content, err := convertContentToInputContent(msg.Content, conversion.cacheBreakpoints)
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
				if conversion.replaysEncrypted(v) {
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

	case "tool":
		// A tool result message.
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

		if len(msg.Content) > 1 {
			secondaryContent, err := convertContentToInputContent(msg.Content[1:], conversion.cacheBreakpoints)
			if err != nil {
				return nil, err
			}
			if len(secondaryContent) > 0 {
				items = append(items, InputMessage{
					Type:    "message",
					Role:    "user",
					Content: secondaryContent,
				})
			}
		}

		if conversion.customCallIDs[msg.ToolCallID] {
			items = append(items, CustomToolCallOutput{
				Type:   "custom_tool_call_output",
				CallID: msg.ToolCallID,
				Output: outputStr,
			})
		} else {
			items = append(items, FunctionCallOutput{
				Type:   "function_call_output",
				CallID: msg.ToolCallID,
				Output: outputStr,
			})
		}
		return items, nil
	}

	return nil, fmt.Errorf("unsupported role %q", msg.Role)
}

// convertContentToInputContent converts content.Content to InputContent array.
// With cacheBreakpoints, a cache hint becomes a prompt cache breakpoint on the
// block before it; otherwise hints are dropped.
func convertContentToInputContent(c content.Content, cacheBreakpoints bool) ([]InputContent, error) {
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
			if cacheBreakpoints && len(inputContent) > 0 {
				last := len(inputContent) - 1
				inputContent[last] = withPromptCacheBreakpoint(inputContent[last], v)
			}
		default:
			return nil, fmt.Errorf("openai responses: unsupported content item type %T", item)
		}
	}

	return inputContent, nil
}

// withPromptCacheBreakpoint returns block with a breakpoint for hint, or block
// unchanged when its type takes no breakpoint.
func withPromptCacheBreakpoint(block InputContent, hint *content.CacheHint) InputContent {
	breakpoint := &PromptCacheBreakpoint{Mode: "explicit"}
	if hint.Duration == "long" {
		breakpoint.TTL = "12h"
	}
	switch b := block.(type) {
	case InputText:
		b.PromptCacheBreakpoint = breakpoint
		return b
	case InputImage:
		b.PromptCacheBreakpoint = breakpoint
		return b
	}
	return block
}
