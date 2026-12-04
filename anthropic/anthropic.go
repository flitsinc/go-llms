package anthropic

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"golang.org/x/oauth2"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
)

type Model struct {
	apiKey              string
	model               string
	endpoint            string
	company             string
	maxTokens           int
	maxThinkingTokens   int
	adaptiveThinking    bool
	thinkingDisplay     ThinkingDisplay
	effort              Effort
	customPayloadValues map[string]any
	betaFeatures        []string
	contextCompaction   *ContextCompaction
	// toolsCacheBreakpoint marks the last tool (see WithToolsCacheBreakpoint).
	toolsCacheBreakpoint bool
	bearerAuth           bool
	httpClient           *http.Client
	// imageLimitOverrides replace the limits of ImageLimitsFor (see
	// WithImageLimits).
	imageLimitOverrides llms.ImageLimits

	// Vertex AI fields
	vertexAI    bool
	tokenSource oauth2.TokenSource
}

const defaultEndpoint = "https://api.anthropic.com/v1/messages"

func New(apiKey, model string) *Model {
	return &Model{
		apiKey:    apiKey,
		model:     model,
		endpoint:  defaultEndpoint,
		company:   "Anthropic",
		maxTokens: 1024,
	}
}

// WithBeta adds an Anthropic beta feature flag to the request.
// Multiple beta features can be added by calling this method multiple times.
func (m *Model) WithBeta(betaFeature string) *Model {
	m.betaFeatures = append(m.betaFeatures, betaFeature)
	return m
}

// WithEndpoint sets the endpoint (and company name) so Anthropic-compatible
// endpoints can be used.
func (m *Model) WithEndpoint(endpoint, company string) *Model {
	m.endpoint = endpoint
	m.company = company
	return m
}

// WithBearerAuth sends the API key as an "Authorization: Bearer" header
// instead of "X-API-Key", for Anthropic-compatible endpoints (set with
// [Model.WithEndpoint]) that authenticate that way, such as OpenRouter's
// Messages API.
func (m *Model) WithBearerAuth() *Model {
	m.bearerAuth = true
	return m
}

// WithVertexAI configures the model to use Google Cloud Vertex AI as the
// endpoint for Anthropic Claude models. Authentication is handled via the
// provided OAuth2 token source (typically from Google Application Default
// Credentials). The model name is embedded in the URL path, and
// anthropic_version is sent in the request body instead of as a header.
func (m *Model) WithVertexAI(ts oauth2.TokenSource, projectID, location string) *Model {
	m.vertexAI = true
	m.tokenSource = ts
	m.company = "Google"
	if location == "global" {
		m.endpoint = fmt.Sprintf(
			"https://aiplatform.googleapis.com/v1/projects/%s/locations/global/publishers/anthropic/models/%s:streamRawPredict",
			projectID, m.model,
		)
	} else {
		m.endpoint = fmt.Sprintf(
			"https://%s-aiplatform.googleapis.com/v1/projects/%s/locations/%s/publishers/anthropic/models/%s:streamRawPredict",
			location, projectID, location, m.model,
		)
	}
	return m
}

func (m *Model) WithMaxTokens(maxTokens int) *Model {
	m.maxTokens = maxTokens
	return m
}

func (m *Model) WithThinking(budgetTokens int) *Model {
	m.maxThinkingTokens = budgetTokens
	m.adaptiveThinking = false
	return m
}

// WithAdaptiveThinking enables adaptive thinking mode, where the model
// dynamically decides when and how much to think based on query complexity.
// This is only supported on Claude Opus 4.6+.
func (m *Model) WithAdaptiveThinking() *Model {
	m.adaptiveThinking = true
	return m
}

// WithThinkingDisplay controls whether (and how) the API returns thinking
// content in the response. On Claude Opus 4.7 the default is
// [ThinkingDisplayOmitted] (empty thinking blocks arrive in the stream);
// set to [ThinkingDisplaySummarized] to receive populated thinking content
// so thinking blocks can be replayed back on subsequent turns. Must be
// combined with [Model.WithAdaptiveThinking] or [Model.WithThinking] for
// the display value to be sent.
func (m *Model) WithThinkingDisplay(display ThinkingDisplay) *Model {
	m.thinkingDisplay = display
	return m
}

// WithEffort controls how many tokens Claude uses when responding, trading off
// between response thoroughness and token efficiency. Supported on Claude Opus
// 4.5 and 4.6. For Opus 4.6, this is the recommended way to control thinking
// depth (combine with WithAdaptiveThinking for best results). EffortMax is only
// available on Opus 4.6.
func (m *Model) WithEffort(effort Effort) *Model {
	m.effort = effort
	return m
}

// WithCustomPayloadValue sets a custom key-value pair in the request payload.
// This is useful for setting provider-specific fields that are not directly
// supported by the library (e.g. "speed": "fast" for Anthropic fast mode).
// WARNING: Do not override core fields (stream, model, messages, max_tokens)
// as this will break response parsing or cause unexpected behavior.
func (m *Model) WithCustomPayloadValue(key string, value any) *Model {
	if m.customPayloadValues == nil {
		m.customPayloadValues = make(map[string]any)
	}
	m.customPayloadValues[key] = value
	return m
}

// WithToolsCacheBreakpoint gives the tool definitions their own prompt cache
// breakpoint. Anthropic renders the tools before the system prompt and reads
// a cached prefix only where an earlier request put a breakpoint. Without
// one on the tools, they are cached only as part of the prefix up to the
// first content.CacheHint, so two requests with the same tools and different
// system prompts share nothing. With this option the last tool, after the
// toolbox's Choice has filtered the list, gets a cache_control, and the
// second request reads the tools the first one wrote.
//
// The marker is a copy of the request's first cache hint, TTL included, and
// is added only when the request has one: a request without cache hints
// stays uncached. Anthropic requires a longer TTL to come before a shorter
// one, and in a valid request the first hint has the longest. Anthropic
// refuses a request with more than maxCacheBreakpoints breakpoints, so the
// marker is left out when the request already has that many (a top-level
// "cache_control" set with [Model.WithCustomPayloadValue] counts as one).
// https://platform.claude.com/docs/en/build-with-claude/prompt-caching
func (m *Model) WithToolsCacheBreakpoint() *Model {
	m.toolsCacheBreakpoint = true
	return m
}

func (m *Model) Company() string {
	return m.company
}

func (m *Model) Model() string {
	return m.model
}

func (m *Model) SetHTTPClient(client *http.Client) {
	m.httpClient = client
}

func (m *Model) Generate(
	ctx context.Context,
	systemPrompt content.Content,
	messages []llms.Message,
	toolbox *tools.Toolbox,
	jsonOutputSchema *tools.ValueSchema,
) llms.ProviderStream {
	debugger := llms.GetDebugger(ctx)

	if err := llms.CheckImageLimits(m.company, m.model, m.imageLimits(), messages); err != nil {
		return &Stream{err: err}
	}

	var apiMessages []message
	for _, msg := range messages {
		apiMessage, err := messageFromLLM(msg)
		if err != nil {
			return &Stream{err: fmt.Errorf("anthropic: failed to convert message role=%s: %w", msg.Role, err)}
		}
		apiMessages = append(apiMessages, apiMessage)
	}

	betaFeatures := m.requestBetaFeatures(messages)

	maxTokens := m.maxTokens + m.maxThinkingTokens
	if m.adaptiveThinking {
		// With adaptive thinking the model decides how much to think, so we
		// only need the output token budget.
		maxTokens = m.maxTokens
	}

	payload := map[string]any{
		"messages":   apiMessages,
		"stream":     true,
		"max_tokens": maxTokens,
	}

	if m.vertexAI {
		// Vertex AI embeds the model in the URL path and requires
		// anthropic_version in the request body.
		payload["anthropic_version"] = "vertex-2023-10-16"
		// Vertex AI requires beta features as a body parameter rather than
		// an HTTP header. Sending them as headers causes 400 errors for
		// certain betas (e.g. context-1m-2025-08-07).
		if len(betaFeatures) > 0 {
			payload["anthropic_beta"] = betaFeatures
		}
	} else {
		payload["model"] = m.model
	}

	var apiSystemPrompt contentList
	if systemPrompt != nil {
		var err error
		apiSystemPrompt, err = contentFromLLM(systemPrompt)
		if err != nil {
			return &Stream{err: fmt.Errorf("anthropic: failed to convert system prompt: %w", err)}
		}
		payload["system"] = apiSystemPrompt
	}

	outputConfig := map[string]any{}

	if jsonOutputSchema != nil {
		schema, err := normalizeOutputSchemaForAnthropic(jsonOutputSchema)
		if err != nil {
			return &Stream{err: fmt.Errorf("anthropic: failed to normalize JSON output schema: %w", err)}
		}
		outputConfig["format"] = map[string]any{
			"type":   "json_schema",
			"schema": schema,
		}
	}

	if toolbox != nil {
		// Build full tool list first.
		allTools, err := toolsFromToolbox(toolbox)
		if err != nil {
			return &Stream{err: err}
		}
		choice := toolbox.Choice

		// Map Choice to Anthropic tool_choice.
		// Anthropic does NOT support an allow-list in tool_choice; it supports:
		// - type: "auto" (model may or may not call a tool)
		// - type: "any" (model must call one of the provided tools)
		// - type: "tool", name: "..." (force a particular tool)
		// - type: "none" (disallow any tool use)
		// Therefore, whenever we must restrict the set of usable tools (AllowOnly or RequireOneOf with multiple),
		// we FILTER the tools array to the allowed subset, because Anthropic cannot take an allowed list separately.
		var toolChoice any
		switch choice.Mode {
		case tools.ChoiceAllowOnly:
			if len(choice.AllowedTools) == 0 {
				// Explicitly disallow tool use for this call; keep the tools list intact for cacheability.
				toolChoice = ToolChoice{Type: "none"}
			} else {
				// Filter to allowed tools; error if none of the allowed tools exist.
				allowed := map[string]bool{}
				for _, name := range choice.AllowedTools {
					allowed[name] = true
				}
				filtered := make([]Tool, 0, len(allTools))
				for _, t := range allTools {
					if allowed[t.Name] {
						filtered = append(filtered, t)
					}
				}
				if len(filtered) == 0 {
					return &Stream{err: fmt.Errorf("anthropic: no allowed tools found in toolbox")}
				}
				allTools = filtered
				toolChoice = ToolChoice{Type: "auto"}
			}
		case tools.ChoiceRequireOneOf:
			switch len(choice.AllowedTools) {
			case 0:
				// Require one-of with empty list means no tools may be used.
				toolChoice = ToolChoice{Type: "none"}
			case 1:
				// Force the single allowed tool by name. Validate that it exists; otherwise return an error.
				name := choice.AllowedTools[0]
				exists := false
				for _, t := range allTools {
					if t.Name == name {
						exists = true
						break
					}
				}
				if !exists {
					return &Stream{err: fmt.Errorf("anthropic: required tool %q not found in toolbox", name)}
				}
				toolChoice = ToolChoice{Type: "tool", Name: name}
				// Note: No need to filter here; forcing a specific tool is supported by Anthropic.
			default:
				// Multiple acceptable tools: filter tools list down to the allowed subset,
				// then set tool_choice to any (must use one of provided).
				allowed := map[string]bool{}
				for _, name := range choice.AllowedTools {
					allowed[name] = true
				}
				filtered := make([]Tool, 0, len(allTools))
				for _, t := range allTools {
					if allowed[t.Name] {
						filtered = append(filtered, t)
					}
				}
				if len(filtered) == 0 {
					return &Stream{err: fmt.Errorf("anthropic: none of the required tools are present in toolbox")}
				}
				allTools = filtered
				toolChoice = ToolChoice{Type: "any"}
			}
		default:
			// ChoiceAny: let the model decide.
			toolChoice = ToolChoice{Type: "auto"}
		}

		if m.toolsCacheBreakpoint && len(allTools) > 0 {
			allTools[len(allTools)-1].CacheControl = m.toolsCacheControl(apiSystemPrompt, apiMessages)
		}
		payload["tools"] = allTools
		payload["tool_choice"] = toolChoice
	}

	if m.adaptiveThinking {
		thinking := map[string]any{
			"type": "adaptive",
		}
		if m.thinkingDisplay != "" {
			thinking["display"] = string(m.thinkingDisplay)
		}
		payload["thinking"] = thinking
	} else if m.maxThinkingTokens > 0 {
		thinking := map[string]any{
			"type":          "enabled",
			"budget_tokens": m.maxThinkingTokens,
		}
		if m.thinkingDisplay != "" {
			thinking["display"] = string(m.thinkingDisplay)
		}
		payload["thinking"] = thinking
	}

	if m.effort != "" {
		outputConfig["effort"] = m.effort
	}

	if c := m.contextCompaction; c != nil {
		contextManagement, err := c.contextManagement()
		if err != nil {
			return &Stream{err: fmt.Errorf("anthropic: %w", err)}
		}
		payload["context_management"] = contextManagement
	}

	for k, v := range m.customPayloadValues {
		payload[k] = v
	}

	if len(outputConfig) > 0 {
		payload["output_config"] = outputConfig
	}

	jsonData, err := json.Marshal(payload)
	if err != nil {
		return &Stream{err: fmt.Errorf("error encoding JSON: %w", err)}
	}

	if debugger != nil {
		debugger.RawRequest(m.endpoint, jsonData)
	}

	req, err := http.NewRequestWithContext(ctx, "POST", m.endpoint, bytes.NewReader(jsonData))
	if err != nil {
		return &Stream{err: fmt.Errorf("error creating request: %w", err)}
	}
	req.Header.Set("Content-Type", "application/json")

	if m.vertexAI {
		// Vertex AI uses OAuth2 Bearer tokens instead of API keys.
		token, err := m.tokenSource.Token()
		if err != nil {
			return &Stream{err: fmt.Errorf("anthropic: failed to get OAuth2 token: %w", err)}
		}
		req.Header.Set("Authorization", "Bearer "+token.AccessToken)
	} else {
		if m.bearerAuth {
			req.Header.Set("Authorization", "Bearer "+m.apiKey)
		} else {
			req.Header.Set("X-API-Key", m.apiKey)
		}
		req.Header.Set("anthropic-version", "2023-06-01")
	}

	// Add beta feature headers if any are configured.
	// For Vertex AI, betas are already included in the request body as
	// anthropic_beta, so we only add them as headers for direct Anthropic.
	if !m.vertexAI {
		for _, beta := range betaFeatures {
			req.Header.Add("anthropic-beta", beta)
		}
	}
	client := m.httpClient
	if client == nil {
		client = http.DefaultClient
	}

	resp, err := client.Do(req)
	if err != nil {
		return &Stream{err: fmt.Errorf("error making request: %w", err)}
	}
	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()
		bodyBytes, readErr := io.ReadAll(resp.Body)
		if readErr == nil && len(bodyBytes) > 0 {
			var anthropicErr struct {
				Type  string `json:"type"`
				Error struct {
					Type    string `json:"type"`
					Message string `json:"message"`
				} `json:"error"`
			}
			if jsonErr := json.Unmarshal(bodyBytes, &anthropicErr); jsonErr == nil && anthropicErr.Type == "error" {
				// Successfully parsed the Anthropic error format
				return &Stream{err: &llms.HTTPError{
					StatusCode: resp.StatusCode,
					Status:     resp.Status,
					ErrorType:  anthropicErr.Error.Type,
					Message:    anthropicErr.Error.Message,
				}}
			}
			// Body read okay, but JSON parsing failed or structure mismatch.
			// Fall through to return status only.
		}
		// Default fallback: Read error, empty body, or failed/unexpected JSON parse.
		return &Stream{err: &llms.HTTPError{
			StatusCode: resp.StatusCode,
			Status:     resp.Status,
		}}
	}

	return &Stream{ctx: ctx, model: m.model, stream: resp.Body, debugger: debugger}
}

type Stream struct {
	ctx         context.Context
	model       string
	stream      io.Reader
	err         error
	message     llms.Message
	lastText    string
	lastThought *content.Thought
	debugger    llms.Debugger

	// pendingCompaction is the compaction block being streamed;
	// lastCompaction is the most recent completed one.
	pendingCompaction *content.Compaction
	lastCompaction    content.Compaction

	// usage is the top-level usage, which excludes compaction iterations;
	// compactionUsage sums those.
	usage           llms.Usage
	compactionUsage llms.Usage
	// finalIterationUsage is the last sampling iteration's usage, whose
	// counts are the effective context size after any compaction.
	finalIterationUsage *llms.Usage
}

var (
	_ llms.CompactionStream   = (*Stream)(nil)
	_ llms.ContextUsageStream = (*Stream)(nil)
)

func (s *Stream) Err() error {
	return s.err
}

func (s *Stream) Message() llms.Message {
	return s.message
}

func (s *Stream) Text() string {
	return s.lastText
}

func (s *Stream) Audio() (string, string) { return "", "" }
func (s *Stream) Image() (string, string) {
	// Anthropic doesn't generate any images as of this writing.
	return "", ""
}

func (s *Stream) Thought() content.Thought {
	if s.lastThought != nil {
		return *s.lastThought
	}
	return content.Thought{}
}

// Compaction returns the compaction block most recently reported with
// llms.StreamStatusCompaction.
func (s *Stream) Compaction() content.Compaction {
	return s.lastCompaction
}

func (s *Stream) ToolCall() llms.ToolCall {
	if len(s.message.ToolCalls) == 0 {
		return llms.ToolCall{}
	}
	return s.message.ToolCalls[len(s.message.ToolCalls)-1]
}

// ContextUsage reports the final sampling iteration, the request's context
// after any compaction, falling back to the top-level usage when the response
// carries no iterations.
// https://platform.claude.com/docs/en/build-with-claude/compaction-threshold#understanding-usage
func (s *Stream) ContextUsage() llms.Usage {
	if s.finalIterationUsage != nil {
		return *s.finalIterationUsage
	}
	return s.usage
}

// Usage is what the request is billed for: the top-level usage plus any
// compaction iterations.
func (s *Stream) Usage() llms.Usage {
	usage := s.usage
	usage.Add(s.compactionUsage)
	return usage
}

// recordUsage applies a cumulative usage snapshot from message_start or
// message_delta.
func (s *Stream) recordUsage(u *usage) {
	// Values are cumulative, so we overwrite the numbers instead of adding.
	// https://docs.anthropic.com/en/docs/build-with-claude/streaming
	if u.CacheReadInputTokens != nil {
		s.usage.CachedInputTokens = *u.CacheReadInputTokens
	}
	if u.CacheCreationInputTokens != nil {
		s.usage.CacheCreationInputTokens = *u.CacheCreationInputTokens
	}
	if u.InputTokens != nil {
		s.usage.InputTokens = *u.InputTokens
	}
	if u.OutputTokens != nil {
		s.usage.OutputTokens = *u.OutputTokens
	}
	if u.Iterations != nil {
		s.recordIterations(u.Iterations)
	}
}

func (s *Stream) Iter() func(yield func(llms.StreamStatus) bool) {
	reader := bufio.NewReader(s.stream)
	return func(yield func(llms.StreamStatus) bool) {
		defer io.Copy(io.Discard, s.stream)
		lastToolCallIndex := -1
		var resetNextArgumentsDelta bool
		// Track content block types by index so we can signal when a thinking block ends
		contentBlockTypeByIndex := map[int]string{}
		// The Anthropic SSE stream follows this pattern:
		// 1. message_start - contains initial message metadata
		// 2. For each content block:
		//    a. content_block_start - signals the beginning of a content block
		//    b. content_block_delta - streams content updates (potentially many)
		//    c. content_block_stop - signals the end of a content block
		// 3. message_delta - contains updates to the message object
		// 4. message_stop - signals the end of the stream
		//
		// There may also be:
		// - ping events throughout (no action needed)
		// - error events (should abort with error)
		for {
			select {
			case <-s.ctx.Done():
				s.err = s.ctx.Err()
				return
			default:
				// Context OK, keep scanning.
			}

			// Read a full logical line using ReadLine to support very long lines
			// (e.g. redacted_thinking blocks with large base64 data).
			var lineBuilder strings.Builder
			for {
				part, isPrefix, err := reader.ReadLine()
				if err != nil {
					if err == io.EOF {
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
			if s.debugger != nil && strings.TrimSpace(rawLine) != "" {
				s.debugger.RawEvent([]byte(rawLine))
			}

			line, ok := strings.CutPrefix(rawLine, "data: ")
			if !ok {
				continue
			}
			var event streamEvent
			if err := json.Unmarshal([]byte(line), &event); err != nil {
				s.err = fmt.Errorf("error unmarshalling event: %w", err)
				return
			}

			switch event.Type {
			case "message_start":
				// Initialize the message with the role from the message_start event
				s.message.Role = event.Message.Role
				if event.Message.ID != "" {
					s.message.ID = event.Message.ID
					if !yield(llms.StreamStatusMessageStart) {
						return
					}
				}
				if u := event.Message.Usage; u != nil {
					s.recordUsage(u)
				}
			case "content_block_start":
				// For now, we only need special handling for tool_use and thinking blocks.
				// Record content block type so we can detect when it stops later.
				contentBlockTypeByIndex[event.Index] = event.ContentBlock.Type
				switch event.ContentBlock.Type {
				case "tool_use":
					lastToolCallIndex = event.Index
					resetNextArgumentsDelta = true
					s.message.ToolCalls = append(s.message.ToolCalls, llms.ToolCall{
						ID:        event.ContentBlock.ID,
						Name:      event.ContentBlock.Name,
						Arguments: event.ContentBlock.Input,
					})
					if !yield(llms.StreamStatusToolCallBegin) {
						return
					}
				case "thinking":
					s.lastThought = &content.Thought{
						Text:      event.ContentBlock.Thinking,
						Signature: event.ContentBlock.Signature,
					}
					s.message.Content.AppendThought(event.ContentBlock.Thinking)
					if event.ContentBlock.Signature != "" {
						s.message.Content.SetThoughtSignature(event.ContentBlock.Signature)
					}
					if !yield(llms.StreamStatusThinking) {
						return
					}
				case "compaction":
					if err := s.startCompaction(*event.ContentBlock); err != nil {
						s.err = err
						return
					}
					// Threshold compaction opens the block before it
					// summarizes, so this arrives while the summary is
					// still being written. An on-demand block arrives
					// whole, so its checkpoint follows immediately.
					if !yield(llms.StreamStatusCompactionStarted) {
						return
					}
				case "redacted_thinking":
					if event.ContentBlock.Data != "" {
						thought := &content.Thought{
							Text:      "(Redacted)",
							Encrypted: event.ContentBlock.Data,
							Summary:   true,
						}
						s.lastThought = thought
						s.message.Content = append(s.message.Content, thought)
					}
					if !yield(llms.StreamStatusThinking) {
						return
					}
				}
			case "content_block_delta":
				switch event.Delta.Type {
				case "text_delta":
					// Regular text delta - append to content
					s.lastText = event.Delta.Text
					s.message.Content.Append(s.lastText)
					if !yield(llms.StreamStatusText) {
						return
					}
				case "input_json_delta":
					if event.Delta.PartialJSON == "" {
						continue
					}
					index := len(s.message.ToolCalls) - 1
					if resetNextArgumentsDelta {
						s.message.ToolCalls[index].Arguments = json.RawMessage(event.Delta.PartialJSON)
						resetNextArgumentsDelta = false
					} else {
						s.message.ToolCalls[index].Arguments = append(
							s.message.ToolCalls[index].Arguments,
							[]byte(event.Delta.PartialJSON)...,
						)
					}
					if !yield(llms.StreamStatusToolCallDelta) {
						return
					}
				case "thinking_delta":
					s.lastThought = &content.Thought{Text: event.Delta.Thinking}
					s.message.Content.AppendThought(event.Delta.Thinking)
					if !yield(llms.StreamStatusThinking) {
						return
					}
					continue
				case "compaction_delta":
					if err := s.appendCompactionDelta(event.Delta); err != nil {
						s.err = err
						return
					}
					continue
				case "signature_delta":
					s.lastThought = &content.Thought{Signature: event.Delta.Signature}
					s.message.Content.SetThoughtSignature(event.Delta.Signature)
					if !yield(llms.StreamStatusThinking) {
						return
					}
					continue
				}
			case "content_block_stop":
				// Signal the end of a content block
				// For tool calls, signal that the tool call is ready
				if event.Index == lastToolCallIndex {
					if !yield(llms.StreamStatusToolCallReady) {
						return
					}
				}
				if contentBlockTypeByIndex[event.Index] == "compaction" && s.finishCompaction() {
					if !yield(llms.StreamStatusCompaction) {
						return
					}
				}
				// For thinking blocks, signal that thinking has finished
				if blockType, ok := contentBlockTypeByIndex[event.Index]; ok {
					if blockType == "thinking" || blockType == "redacted_thinking" {
						if !yield(llms.StreamStatusThinkingDone) {
							return
						}
					}
					delete(contentBlockTypeByIndex, event.Index)
				}
			case "message_delta":
				// Update usage statistics
				if u := event.Usage; u != nil {
					s.recordUsage(u)
				}
				// Check stop reason
				if event.Delta.StopReason != "" &&
					event.Delta.StopReason != "tool_use" &&
					event.Delta.StopReason != "end_turn" &&
					event.Delta.StopReason != "compaction" {
					if event.Delta.StopReason == "max_tokens" {
						s.err = fmt.Errorf("%w (stop_reason=%q)", llms.ErrOutputTruncated, event.Delta.StopReason)
					} else {
						s.err = fmt.Errorf("unexpected stop reason: %q", event.Delta.StopReason)
					}
					return
				}
			case "message_stop":
				// End of the message stream
				return
			case "ping":
				// Ignore ping events
				continue
			case "error":
				// Handle error events
				if event.Error != nil {
					s.err = fmt.Errorf("API error: %s - %s", event.Error.Type, event.Error.Message)
					return
				}
			default:
				// TODO: Log unknown event type
			}
		}
	}
}

func toolsFromToolbox(toolbox *tools.Toolbox) ([]Tool, error) {
	toolDefs := []Tool{}
	for _, t := range toolbox.All() {
		switch g := t.Grammar().(type) {
		case tools.JSONGrammar:
			schema := g.Schema()
			toolDefs = append(toolDefs, Tool{
				Name:        schema.Name,
				Description: schema.Description,
				InputSchema: schema.Parameters,
			})
		default:
			return nil, fmt.Errorf("anthropic: unsupported tool grammar type %T", g)
		}
	}
	return toolDefs, nil
}

func Tools(toolbox *tools.Toolbox) []Tool {
	toolDefs, err := toolsFromToolbox(toolbox)
	if err != nil {
		panic(err)
	}
	return toolDefs
}

// mediaSource is the source of an image or document block: the bytes of a
// data URI, or a URL Anthropic fetches.
func mediaSource(url string) (*source, error) {
	if !strings.HasPrefix(url, "data:") {
		return &source{Type: "url", URL: url}, nil
	}
	mimeType, data, ok := content.ParseDataURI(url)
	if !ok {
		return nil, fmt.Errorf("unsupported data URI format %q", url)
	}
	return &source{Type: "base64", MediaType: mimeType, Data: data}, nil
}

func contentFromLLM(llmContent content.Content) (contentList, error) {
	cl := []contentItem{}
	for _, item := range llmContent {
		var ci contentItem
		switch v := item.(type) {
		case *content.Text:
			// Skip text blocks that are empty or contain only whitespace.
			if strings.TrimSpace(v.Text) == "" {
				continue
			}
			ci.Type = "text"
			ci.Text = v.Text
		case *content.ImageURL:
			src, err := mediaSource(v.URL)
			if err != nil {
				return nil, err
			}
			ci.Type = "image"
			ci.Source = src
		case *content.DocumentURL:
			src, err := mediaSource(v.URL)
			if err != nil {
				return nil, err
			}
			ci.Type = "document"
			ci.Source = src
			ci.Title = v.Filename
		case *content.JSON:
			ci.Type = "text"
			ci.Text = string(v.Data)
		case *content.Thought:
			if v.Encrypted != "" {
				ci.Type = "redacted_thinking"
				ci.Data = v.Encrypted
			} else {
				ci.Type = "thinking"
				thinking := v.Text
				ci.Thinking = &thinking
				ci.Signature = v.Signature
			}
		case *content.Compaction:
			compaction, err := compactionContentItem(v)
			if err != nil {
				return nil, err
			}
			ci = compaction
		case *content.CacheHint:
			// Add cache control to the previous content item.
			if i := len(cl) - 1; i >= 0 {
				cl[i].CacheControl = cacheControlFromHint(v)
			}
			continue // Skip appending empty content item
		default:
			return nil, fmt.Errorf("unsupported content item type %T", item)
		}
		cl = append(cl, ci)
	}
	return cl, nil
}

func cacheControlFromHint(hint *content.CacheHint) *cacheControl {
	cc := &cacheControl{Type: "ephemeral"}
	switch hint.Duration {
	case "short":
		cc.TTL = "5m"
	case "long":
		cc.TTL = "1h"
	}
	return cc
}

// maxCacheBreakpoints is how many cache_control markers Anthropic accepts in
// one request.
const maxCacheBreakpoints = 4

// toolsCacheControl is the marker [Model.WithToolsCacheBreakpoint] puts on
// the last tool: a copy of the first cache_control in system and messages,
// or nil when they have none or the request has no breakpoint left.
func (m *Model) toolsCacheControl(system contentList, messages []message) *cacheControl {
	var first *cacheControl
	breakpoints := 0
	if _, ok := m.customPayloadValues["cache_control"]; ok {
		// Top-level automatic caching places a breakpoint of its own.
		breakpoints++
	}
	count := func(items contentList) {
		for _, item := range items {
			if item.CacheControl == nil {
				continue
			}
			if first == nil {
				first = item.CacheControl
			}
			breakpoints++
		}
	}
	count(system)
	for _, msg := range messages {
		count(msg.Content)
	}
	if first == nil || breakpoints >= maxCacheBreakpoints {
		return nil
	}
	marker := *first
	return &marker
}

func messageFromLLM(m llms.Message) (message, error) {
	messageContent := m.Content
	var toolCacheControl *cacheControl
	if m.Role == "tool" {
		// A tool result is one cacheable block. Its nested text and images
		// cannot carry breakpoints, including when the result itself is empty.
		messageContent = make(content.Content, 0, len(m.Content))
		for _, item := range m.Content {
			if hint, ok := item.(*content.CacheHint); ok {
				toolCacheControl = cacheControlFromHint(hint)
				continue
			}
			messageContent = append(messageContent, item)
		}
	}
	apiContent, err := contentFromLLM(messageContent)
	if err != nil {
		return message{}, err
	}
	switch m.Role {
	case "tool":
		// Anthropic expects tool results to be from the user, wrapped in a specific structure.
		return message{
			Role: "user",
			Content: []contentItem{
				{
					Type:         "tool_result",
					ToolUseID:    m.ToolCallID,
					Content:      apiContent,
					IsError:      m.IsError,
					CacheControl: toolCacheControl,
				},
			},
		}, nil
	case "assistant":
		for _, toolCall := range m.ToolCalls {
			apiContent = append(apiContent, contentItem{
				Type:  "tool_use",
				ID:    toolCall.ID,
				Name:  toolCall.Name,
				Input: toolCall.Arguments,
			})
		}
	}
	// Only add a default empty text content if apiContent is genuinely empty
	// (i.e., no original content AND no tool calls were added).
	if len(apiContent) == 0 {
		apiContent = []contentItem{{Type: "text", Text: ""}}
	}
	return message{
		Role:    m.Role,
		Content: apiContent,
	}, nil
}
