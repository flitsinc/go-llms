package openai

import (
	"fmt"
	"net/url"
	"slices"
	"strings"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
)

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

// inputConversion holds what converting a conversation to Responses API input
// items needs to know beyond each individual message.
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
	// encryptedReasoningOnly omits reasoning items that cannot replay encrypted
	// content to this endpoint and clears sibling item IDs on that assistant
	// message (see ResponsesAPI.WithEncryptedReasoningOnly).
	encryptedReasoningOnly bool
}

// newInputConversion prepares the conversion of a request's system prompt and
// messages to endpoint under this configuration.
func (c *responsesConfig) newInputConversion(messages []llms.Message, endpoint string) inputConversion {
	conversion := inputConversion{
		reasoningEndpoint:      reasoningEndpoint(endpoint),
		cacheBreakpoints:       c.promptCacheBreakpoints,
		encryptedReasoningOnly: c.encryptedReasoningOnly,
	}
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

// systemPromptInput places a system prompt: a single text in top-level
// instructions, anything else in a leading system input item. With cache
// breakpoints it always takes the item, because instructions cannot carry a
// breakpoint and, from GPT-6.2 on, are rendered after the input and never
// cached.
func (c inputConversion) systemPromptInput(systemPrompt content.Content) (string, []ResponseInput, error) {
	if text, ok := systemPrompt.AsString(); ok && !c.cacheBreakpoints {
		return text, nil, nil
	}
	parts, err := c.inputContent(systemPrompt)
	if err != nil {
		return "", nil, err
	}
	return "", []ResponseInput{InputMessage{
		Type:    "message",
		Role:    "system",
		Content: parts, // can be empty slice
	}}, nil
}

// replaysEncrypted reports whether a thought's encrypted content goes to this
// request's endpoint: only when the thought records that the same Responses
// endpoint produced it. Content from elsewhere, or without that record (a
// consumer that dropped the metadata), stays behind; the thought then replays
// by ID unless encryptedReasoningOnly is set, in which case it is omitted.
func (c inputConversion) replaysEncrypted(t *content.Thought) bool {
	if t.Encrypted == "" || c.reasoningEndpoint == "" || t.Metadata[reasoningEndpointKey] != c.reasoningEndpoint {
		return false
	}
	format := t.Metadata[reasoningFormatKey]
	return format == "" || format == responsesReasoningFormat
}

// convertMessages converts a conversation's messages to ResponseInput items,
// keeping each parallel tool batch's outputs contiguous before flushing any
// secondary user messages (such as tool-result images). Mirrors
// chatMessagesFromLLM for the Chat Completions API (ISS-2164).
func (c inputConversion) convertMessages(messages []llms.Message) ([]ResponseInput, error) {
	var items []ResponseInput
	var held []ResponseInput
	for _, msg := range messages {
		if msg.Role == "tool" {
			output, extra, err := c.convertToolMessage(msg)
			if err != nil {
				return nil, fmt.Errorf("failed to convert message role=%s: %w", msg.Role, err)
			}
			items = append(items, output)
			if extra != nil {
				held = append(held, *extra)
			}
			continue
		}
		converted, err := c.convertNonToolMessage(msg)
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

// convertNonToolMessage converts a non-tool llms.Message to ResponseInput items.
func (c inputConversion) convertNonToolMessage(msg llms.Message) ([]ResponseInput, error) {
	var items []ResponseInput

	switch msg.Role {
	case "user", "system", "developer":
		parts, err := c.inputContent(msg.Content)
		if err != nil {
			return nil, err
		}
		items = append(items, InputMessage{
			Type:    "message",
			Role:    msg.Role,
			Content: parts, // can be empty slice
		})
		return items, nil

	case "assistant":
		// When encryptedReasoningOnly drops a reasoning item on this message,
		// sibling item IDs (OutputMessage.ID, FunctionCall.ID, CustomToolCall.ID)
		// must also be cleared so the endpoint never sees an item ID paired with
		// a missing reasoning item (e.g. after switching routes mid-conversation).
		clearItemIDs := false
		if c.encryptedReasoningOnly {
			for _, item := range msg.Content {
				if t, ok := item.(*content.Thought); ok && t.ID != "" && !c.replaysEncrypted(t) {
					clearItemIDs = true
					break
				}
			}
		}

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
				if !clearItemIDs {
					msgID = msg.ID
				}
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
				// ImageGenerationCall is a bare server-side item ID reference
				// with no payload, so skip it on endpoints without item storage.
				if itemID := v.Metadata["openai:item_id"]; itemID != "" && !c.encryptedReasoningOnly {
					flushOutput()
					items = append(items, ImageGenerationCall{Type: "image_generation_call", ID: itemID})
				}
			case *content.Thought:
				if v.ID == "" || seenReasoningIDs[v.ID] {
					continue
				}
				replaysEncrypted := c.replaysEncrypted(v)
				if c.encryptedReasoningOnly && !replaysEncrypted {
					continue
				}
				flushOutput()
				// Encrypted content carries the reasoning itself, so OpenAI
				// need not find the item in the organization that stored it.
				// The ID still goes along: OpenAI checks it against the
				// content, and refuses a stored message replayed by ID without
				// the reasoning item that preceded it. Content from another
				// endpoint is left out (see replaysEncrypted), as is the
				// content of thoughts recorded before it was requested; by
				// default those replay by ID (and resolve only in the storing
				// organization), while WithEncryptedReasoningOnly omits them
				// alongside their sibling item IDs. A thought without an ID did
				// not come from the Responses API (Anthropic's redacted
				// thinking also carries Encrypted) and is skipped above.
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
			if !clearItemIDs && (itemType == "function_call" || itemType == "custom_tool_call") {
				itemID = tc.Metadata["openai:item_id"]
				if itemID == "" {
					return nil, fmt.Errorf("Responses API tool call %q is missing openai:item_id metadata for replay", tc.ID)
				}
			}

			// Native Responses API output items retain their original item IDs
			// unless their paired reasoning was dropped under
			// encryptedReasoningOnly. Tool calls from Chat Completions or
			// another provider have no Responses item identity, so ID stays
			// empty and the Responses API treats them as newly supplied history
			// items. call_id still links each call to its function_call_output.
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

// convertToolMessage converts a single tool result into its
// function_call_output / custom_tool_call_output item and any secondary
// content (such as a screenshot image) as a separate user InputMessage.
// convertMessages holds secondary user messages until the end of the tool batch
// so endpoints that reject interleaved user messages inside a parallel tool
// batch (such as Vertex Meta Muse Ember) see all tool outputs together first.
func (c inputConversion) convertToolMessage(msg llms.Message) (ResponseInput, *InputMessage, error) {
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
		secondaryContent, err := c.inputContent(msg.Content[1:])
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

	if c.customCallIDs[msg.ToolCallID] {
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

// inputContent converts content.Content to InputContent array. With
// cacheBreakpoints, a cache hint becomes a prompt cache breakpoint on the
// block before it; otherwise hints are dropped.
func (c inputConversion) inputContent(items content.Content) ([]InputContent, error) {
	var inputContent []InputContent

	for _, item := range items {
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
			if c.cacheBreakpoints && len(inputContent) > 0 {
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
