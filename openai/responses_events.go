package openai

import (
	"encoding/json"
	"fmt"
	"maps"
	"strings"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
)

// responsesEventProcessor contains the shared state and logic for processing
// Responses API streaming events. It is embedded by both ResponsesStream (SSE)
// and WebSocketStream (WebSocket) to avoid duplicating event-handling code.
type responsesEventProcessor struct {
	message              llms.Message
	lastText             string
	lastImage            struct{ URL, MIME string }
	usage                *responsesUsage
	lastThought          *content.Thought
	activeToolCall       *llms.ToolCall
	argumentFinalization *toolArgumentFinalization
	responseID           string
	debugger             llms.Debugger
	err                  error
	processedImageIDs    map[string]bool
	// lastSearch holds the most recently completed provider-run search (web_search / x_search),
	// surfaced via StreamStatusSearch so a UI can show what the model looked up.
	lastSearch llms.SearchActivity
	// hostedSearch tracks in-flight provider-executed search sub-calls (xAI's x_search runs
	// x_user_search / x_keyword_search server-side) by their output item id, so the streamed
	// query can be accumulated and surfaced once the call completes.
	hostedSearch map[string]*hostedSearchCall
	// lastCompaction is the most recent server-side compaction item, surfaced
	// via StreamStatusCompaction.
	lastCompaction content.Compaction
	// reasoningEndpoint identifies the endpoint the response comes from (see
	// reasoningEndpoint), recorded on each thought with encrypted content.
	reasoningEndpoint string
}

// recordReasoningContent stores a reasoning item's encrypted content on its
// thought together with where it came from, so a later request replays it
// only to the endpoint that can read it.
func (p *responsesEventProcessor) recordReasoningContent(thought *content.Thought, encrypted string) {
	thought.Encrypted = encrypted
	if thought.Metadata == nil {
		thought.Metadata = map[string]string{}
	}
	thought.Metadata[reasoningFormatKey] = responsesReasoningFormat
	if p.reasoningEndpoint != "" {
		thought.Metadata[reasoningEndpointKey] = p.reasoningEndpoint
	}
}

// Compaction returns the compaction item most recently reported with
// llms.StreamStatusCompaction.
func (p *responsesEventProcessor) Compaction() content.Compaction {
	return p.lastCompaction
}

type toolArgumentFinalization struct {
	arguments json.RawMessage
}

// hostedSearchCall accumulates a provider-executed search sub-call until it completes.
type hostedSearchCall struct {
	source string
	input  strings.Builder
}

// processImageItem processes a single image_generation_call item and yields
// StreamStatusImage. It returns true when the caller should stop processing
// (i.e. the yield callback returned false).
func (p *responsesEventProcessor) processImageItem(
	raw json.RawMessage,
	yield func(llms.StreamStatus) bool,
) (stop bool) {
	var img struct {
		ID            string `json:"id"`
		Background    string `json:"background"`
		OutputFormat  string `json:"output_format"`
		Quality       string `json:"quality"`
		Result        string `json:"result"`
		RevisedPrompt string `json:"revised_prompt"`
		Size          string `json:"size"`
	}
	if err := json.Unmarshal(raw, &img); err != nil {
		p.err = fmt.Errorf("failed to parse image generation result: %w", err)
		return true
	}
	// Only check that result is non-empty. OpenAI may report status as
	// "generating" even when the full image result is included (observed
	// with partial_images >= 1 in output_item.done and response.completed).
	if img.Result == "" {
		return false
	}
	// Skip if already processed via response.output_item.done.
	if p.processedImageIDs[img.ID] {
		return false
	}
	if p.processedImageIDs == nil {
		p.processedImageIDs = make(map[string]bool)
	}
	p.processedImageIDs[img.ID] = true

	mime := "image/png"
	switch img.OutputFormat {
	case "png":
		mime = "image/png"
	case "jpeg", "jpg":
		mime = "image/jpeg"
	case "webp":
		mime = "image/webp"
	case "gif":
		mime = "image/gif"
	}
	dataURI := content.BuildDataURI(mime, img.Result)
	p.lastImage.URL = dataURI
	p.lastImage.MIME = mime
	p.message.Content = append(p.message.Content, &content.ImageURL{
		URL:      dataURI,
		MimeType: mime,
		Metadata: map[string]string{"openai:item_id": img.ID},
	})
	if !yield(llms.StreamStatusImage) {
		return true
	}
	return false
}

// processEvent handles a single parsed ResponseStreamEvent.
// It calls yield() for each StreamStatus produced (some events produce multiple).
// Returns done=true when the stream should end.
func (p *responsesEventProcessor) processEvent(
	event ResponseStreamEvent,
	rawJSON []byte,
	yield func(llms.StreamStatus) bool,
) (done bool) {
	switch event.Type {
	case "response.created":
		p.message.Role = "assistant"
		var resp struct {
			ID string `json:"id"`
		}
		if err := json.Unmarshal(event.Response, &resp); err == nil {
			p.responseID = resp.ID
		}

	case "response.output_item.added":
		var item struct {
			Type  string `json:"type"`
			ID    string `json:"id"`
			Phase string `json:"phase"`
		}
		if err := json.Unmarshal(event.Item, &item); err == nil {
			switch item.Type {
			case "message":
				p.message.ID = item.ID
				if item.Phase != "" {
					if p.message.Metadata == nil {
						p.message.Metadata = make(map[string]string)
					}
					p.message.Metadata["openai:phase"] = item.Phase
				} else if p.message.Metadata != nil {
					delete(p.message.Metadata, "openai:phase")
					if len(p.message.Metadata) == 0 {
						p.message.Metadata = nil
					}
				}
				if !yield(llms.StreamStatusMessageStart) {
					return true
				}
			case "function_call":
				if p.activeToolCall != nil {
					if !yield(llms.StreamStatusToolCallReady) {
						return true
					}
				}
				var fc FunctionCall
				if err := json.Unmarshal(event.Item, &fc); err == nil {
					metadata := map[string]string{
						"openai:item_id":   fc.ID,
						"openai:item_type": item.Type,
					}
					llmToolCall := llms.ToolCall{
						ID:        fc.CallID,
						Name:      fc.Name,
						Arguments: json.RawMessage{},
						Metadata:  metadata,
					}
					p.message.ToolCalls = append(p.message.ToolCalls, llmToolCall)
					p.activeToolCall = &p.message.ToolCalls[len(p.message.ToolCalls)-1]
					p.argumentFinalization = &toolArgumentFinalization{}
					if !yield(llms.StreamStatusToolCallBegin) {
						return true
					}
				}
			case "custom_tool_call":
				var ctc struct {
					Type   string `json:"type"`
					ID     string `json:"id"`
					Name   string `json:"name"`
					CallID string `json:"call_id"`
					Input  string `json:"input"`
				}
				if err := json.Unmarshal(event.Item, &ctc); err != nil {
					ctc.ID = item.ID
					ctc.Name = "custom"
				}
				// xAI executes its Agent Tool sub-tools server-side (e.g. x_search's
				// x_user_search / x_keyword_search) and streams them as custom_tool_calls
				// before continuing to the final message. These are hosted, not client tools,
				// so they must not be surfaced for execution — the turn loop would otherwise
				// fail with "tool not found". Instead, track them so the search query can be
				// surfaced as StreamStatusSearch once the call completes.
				if isHostedResponsesToolCall(ctc.CallID) {
					// A new output item finalizes any still-active client tool call, the
					// same invariant the non-hosted paths keep below; otherwise a client
					// tool could stay open across the hosted call until response.completed.
					if p.activeToolCall != nil {
						if !yield(llms.StreamStatusToolCallReady) {
							return true
						}
						p.activeToolCall = nil
					}
					p.argumentFinalization = nil
					if p.hostedSearch == nil {
						p.hostedSearch = map[string]*hostedSearchCall{}
					}
					tracked := &hostedSearchCall{source: "x"}
					tracked.input.WriteString(ctc.Input)
					p.hostedSearch[ctc.ID] = tracked
					break
				}
				if p.activeToolCall != nil {
					if !yield(llms.StreamStatusToolCallReady) {
						return true
					}
				}
				metadata := map[string]string{
					"openai:item_id":   ctc.ID,
					"openai:item_type": item.Type,
				}
				llmToolCall := llms.ToolCall{
					ID:        ctc.CallID,
					Name:      ctc.Name,
					Arguments: json.RawMessage(ctc.Input),
					Metadata:  metadata,
				}
				p.message.ToolCalls = append(p.message.ToolCalls, llmToolCall)
				p.activeToolCall = &p.message.ToolCalls[len(p.message.ToolCalls)-1]
				p.argumentFinalization = nil
				if !yield(llms.StreamStatusToolCallBegin) {
					return true
				}
			case "compaction":
				// The item is added before it is done. In live runs
				// (2026-10-04) compaction before the answer delivered both
				// events together, so this only leads the checkpoint by a
				// useful margin for compaction that runs mid-response.
				if !yield(llms.StreamStatusCompactionStarted) {
					return true
				}
			case "reasoning":
				p.message.Content.AppendThoughtWithID(item.ID, "", true)
				p.lastThought = &content.Thought{ID: item.ID, Summary: true}
				if !yield(llms.StreamStatusThinking) {
					return true
				}
			}
		}

	case "response.output_text.delta":
		var delta struct {
			Delta string `json:"delta"`
		}
		if err := json.Unmarshal(rawJSON, &delta); err == nil {
			p.lastText = delta.Delta
			p.message.Content.Append(p.lastText)
			if p.lastText != "" {
				if !yield(llms.StreamStatusText) {
					return true
				}
			}
		}

	case "response.function_call_arguments.delta":
		if p.activeToolCall != nil {
			var delta struct {
				Delta string `json:"delta"`
			}
			if err := json.Unmarshal(rawJSON, &delta); err == nil {
				p.activeToolCall.Arguments = append(p.activeToolCall.Arguments, []byte(delta.Delta)...)
				if !yield(llms.StreamStatusToolCallDelta) {
					return true
				}
			}
		}

	case "response.function_call_arguments.done":
		if p.activeToolCall != nil {
			var done struct {
				Arguments *string `json:"arguments"`
			}
			if err := json.Unmarshal(rawJSON, &done); err == nil &&
				done.Arguments != nil && p.argumentFinalization != nil {
				p.argumentFinalization.arguments = make(json.RawMessage, len(*done.Arguments))
				copy(p.argumentFinalization.arguments, *done.Arguments)
			}
			if !yield(llms.StreamStatusToolCallReady) {
				return true
			}
			p.activeToolCall = nil
		}

	case "response.custom_tool_call_input.delta":
		var delta struct {
			Delta  string `json:"delta"`
			ItemID string `json:"item_id"`
		}
		if err := json.Unmarshal(rawJSON, &delta); err == nil {
			// Route by item id: a tracked hosted x_search sub-call owns its deltas even if a
			// client tool is still active, so its query is never merged into the wrong tool.
			if tracked := p.hostedSearch[delta.ItemID]; tracked != nil {
				tracked.input.WriteString(delta.Delta)
			} else if p.activeToolCall != nil {
				p.activeToolCall.Arguments = append(p.activeToolCall.Arguments, []byte(delta.Delta)...)
				if !yield(llms.StreamStatusToolCallDelta) {
					return true
				}
			}
		}

	case "response.custom_tool_call_input.done":
		var done struct {
			ItemID string `json:"item_id"`
		}
		_ = json.Unmarshal(rawJSON, &done)
		// A hosted x_search sub-call's done belongs to that hosted item, not a client tool, so
		// it must not finalize an unrelated client tool whose deltas are still streaming. The
		// hosted query surfaces later on output_item.done.
		if p.hostedSearch[done.ItemID] != nil {
			break
		}
		if p.activeToolCall != nil {
			if !yield(llms.StreamStatusToolCallReady) {
				return true
			}
			p.activeToolCall = nil
		}

	case "response.reasoning_summary_part.added":
		var partEvent struct {
			Part struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"part"`
			ItemID string `json:"item_id"`
		}
		if err := json.Unmarshal(rawJSON, &partEvent); err == nil && partEvent.Part.Text != "" {
			p.message.Content.AppendThoughtWithID(partEvent.ItemID, partEvent.Part.Text, true)
			p.lastThought = &content.Thought{ID: partEvent.ItemID, Text: partEvent.Part.Text, Summary: true}
			if !yield(llms.StreamStatusThinking) {
				return true
			}
		}

	case "response.reasoning_summary_part.done":
		// Complete text already streamed via delta events.

	case "response.reasoning_summary_text.delta":
		var deltaEvent struct {
			Delta  string `json:"delta"`
			ItemID string `json:"item_id"`
		}
		if err := json.Unmarshal(rawJSON, &deltaEvent); err == nil && deltaEvent.Delta != "" {
			p.message.Content.AppendThoughtWithID(deltaEvent.ItemID, deltaEvent.Delta, true)
			p.lastThought = &content.Thought{ID: deltaEvent.ItemID, Text: deltaEvent.Delta, Summary: true}
			if !yield(llms.StreamStatusThinking) {
				return true
			}
		}

	case "response.reasoning_summary_text.done":
		var doneEvent struct {
			Text   string `json:"text"`
			ItemID string `json:"item_id"`
		}
		if err := json.Unmarshal(rawJSON, &doneEvent); err == nil {
			thought := p.message.Content.AppendThoughtWithID(doneEvent.ItemID, "", true)
			if doneEvent.Text != "" {
				thought.Text = doneEvent.Text
			}
			thought.Summary = true
			p.lastThought = nil
			if !yield(llms.StreamStatusThinkingDone) {
				return true
			}
		}

	case "response.output_item.done":
		var itemHdr struct {
			Type   string `json:"type"`
			Status string `json:"status"`
			ID     string `json:"id"`
		}
		if err := json.Unmarshal(event.Item, &itemHdr); err == nil {
			switch itemHdr.Type {
			case "web_search_call":
				// A completed provider-run web search. The query lives in the search action,
				// which also carries the result sources; open_page / find actions carry a URL
				// instead, so they yield no query.
				var wsc struct {
					Action struct {
						Type    string `json:"type"`
						Query   string `json:"query"`
						Sources []struct {
							URL   string `json:"url"`
							Title string `json:"title"`
						} `json:"sources"`
					} `json:"action"`
				}
				if err := json.Unmarshal(event.Item, &wsc); err == nil && wsc.Action.Query != "" {
					sources := make([]llms.SearchSource, 0, len(wsc.Action.Sources))
					for _, source := range wsc.Action.Sources {
						if source.URL != "" {
							sources = append(sources, llms.SearchSource{Title: source.Title, URL: source.URL})
						}
					}
					p.lastSearch = llms.SearchActivity{
						Source:      "web",
						Query:       wsc.Action.Query,
						ResultCount: len(sources),
						Sources:     sources,
					}
					if !yield(llms.StreamStatusSearch) {
						return true
					}
				}
			case "custom_tool_call":
				// A completed hosted x_search sub-call: surface its accumulated query.
				if tracked := p.hostedSearch[itemHdr.ID]; tracked != nil {
					delete(p.hostedSearch, itemHdr.ID)
					if query := extractSearchQuery(tracked.input.String()); query != "" {
						p.lastSearch = llms.SearchActivity{Source: tracked.source, Query: query}
						if !yield(llms.StreamStatusSearch) {
							return true
						}
					}
				}
			case "image_generation_call":
				if p.processImageItem(event.Item, yield) {
					return true
				}
				if event.Usage != nil {
					p.usage = event.Usage
				}
			case "compaction":
				// A checkpoint that cannot be read would leave the caller replaying
				// the full history without knowing why, so it fails the stream.
				var item CompactionItem
				if err := json.Unmarshal(event.Item, &item); err != nil {
					p.err = fmt.Errorf("failed to parse compaction item: %w", err)
					return true
				}
				if item.EncryptedContent == "" {
					p.err = fmt.Errorf("compaction item %q has no encrypted_content", item.ID)
					return true
				}
				compaction := &content.Compaction{Provider: content.CompactionProviderOpenAI, ID: item.ID, Encrypted: item.EncryptedContent}
				p.message.Content = append(p.message.Content, compaction)
				p.lastCompaction = *compaction
				if !yield(llms.StreamStatusCompaction) {
					return true
				}
			case "reasoning":
				var reasoningItem Reasoning
				if err := json.Unmarshal(event.Item, &reasoningItem); err == nil {
					var summaryBuilder strings.Builder
					for _, part := range reasoningItem.Summary {
						if part.Text == "" {
							continue
						}
						if summaryBuilder.Len() > 0 {
							summaryBuilder.WriteString("\n")
						}
						summaryBuilder.WriteString(part.Text)
					}
					thought := p.message.Content.AppendThoughtWithID(reasoningItem.ID, "", true)
					if summaryBuilder.Len() > 0 {
						thought.Text = summaryBuilder.String()
					}
					if reasoningItem.EncryptedContent != "" {
						p.recordReasoningContent(thought, reasoningItem.EncryptedContent)
						// Consumers that keep thoughts from the stream rather
						// than from Message() only see the content through
						// Thought(), so it streams as one more piece of the
						// thought: empty text, the content and its provenance.
						p.lastThought = &content.Thought{
							ID:        thought.ID,
							Encrypted: thought.Encrypted,
							Metadata:  maps.Clone(thought.Metadata),
							Summary:   true,
						}
						if !yield(llms.StreamStatusThinking) {
							return true
						}
					}
					if p.lastThought != nil {
						p.lastThought = nil
						if !yield(llms.StreamStatusThinkingDone) {
							return true
						}
					}
				}
			}
		}

	case "response.image_generation_call.in_progress",
		"response.image_generation_call.generating",
		"response.image_generation_call.partial_image":
		// Ignored for now.

	case "response.failed":
		usage, err := event.responseFailure()
		if usage != nil {
			p.usage = usage
		}
		p.err = err
		return true

	case "response.incomplete":
		if event.Response == nil {
			p.err = fmt.Errorf("response.incomplete event with no payload")
		} else {
			var response struct {
				Usage             *responsesUsage `json:"usage"`
				IncompleteDetails *struct {
					Reason string `json:"reason"`
				} `json:"incomplete_details"`
			}
			if err := json.Unmarshal(event.Response, &response); err != nil {
				p.err = fmt.Errorf("response.incomplete: failed to parse payload: %w", err)
			} else {
				if response.Usage != nil {
					p.usage = response.Usage
				}
				reason := "unknown"
				if response.IncompleteDetails != nil {
					reason = response.IncompleteDetails.Reason
				}
				switch reason {
				case "max_output_tokens":
					p.err = fmt.Errorf("%w (reason=%q)", llms.ErrOutputTruncated, reason)
				default:
					p.err = fmt.Errorf("response incomplete (reason=%q)", reason)
				}
			}
		}

		if p.activeToolCall != nil {
			if !yield(llms.StreamStatusToolCallReady) {
				return true
			}
			p.activeToolCall = nil
		}
		return true

	case "response.completed":
		if event.Response != nil {
			var response struct {
				Usage  *responsesUsage   `json:"usage"`
				Output []json.RawMessage `json:"output"`
			}
			if err := json.Unmarshal(event.Response, &response); err == nil {
				if response.Usage != nil {
					p.usage = response.Usage
				}
				// Extract images from output items that weren't delivered
				// via response.output_item.done. OpenAI requires partial_images > 0
				// in the ImageGenerationTool config for streaming to include image
				// data in output_item.done; without it, result is empty there and
				// only available here in the completed response.
				for _, raw := range response.Output {
					var hdr struct {
						Type string `json:"type"`
					}
					if err := json.Unmarshal(raw, &hdr); err != nil || hdr.Type != "image_generation_call" {
						continue
					}
					if p.processImageItem(raw, yield) {
						return true
					}
				}
			}
		}

		if p.activeToolCall != nil {
			if !yield(llms.StreamStatusToolCallReady) {
				return true
			}
			p.activeToolCall = nil
		}
		return true

	case "error":
		if event.Error != nil {
			p.err = event.Error.err(event.Status)
		}
		return true
	}

	return false
}

// A response.failed event carries its error inside the response, unlike
// the top-level error event used for rejected requests.
func (e ResponseStreamEvent) responseFailure() (*responsesUsage, error) {
	var response struct {
		Error *StreamError    `json:"error"`
		Usage *responsesUsage `json:"usage"`
	}
	if err := json.Unmarshal(e.Response, &response); err != nil {
		return nil, fmt.Errorf("response.failed: failed to parse payload: %w", err)
	}
	if response.Error == nil {
		return response.Usage, fmt.Errorf("response.failed without error details")
	}
	return response.Usage, response.Error.err(e.Status)
}

// isHostedResponsesToolCall reports whether a Responses API custom_tool_call is a
// provider-executed (hosted) Agent Tool call rather than a client tool the caller must
// run. xAI streams its server-side x_search sub-tools (x_user_search, x_keyword_search,
// x_semantic_search, x_thread_fetch) as custom_tool_calls with a call_id prefixed "xs_";
// the client must not try to execute them.
func isHostedResponsesToolCall(callID string) bool {
	return strings.HasPrefix(callID, "xs_")
}

// extractSearchQuery pulls the human-readable query out of a hosted search sub-call's JSON input
// (e.g. x_user_search's {"query":"..."}). It falls back across the field names xAI's x_search
// sub-tools use, and returns "" when the input is empty, not JSON, or carries no recognizable query.
func extractSearchQuery(input string) string {
	input = strings.TrimSpace(input)
	if input == "" {
		return ""
	}
	var fields struct {
		Query   string `json:"query"`
		Keyword string `json:"keyword"`
		Handle  string `json:"handle"`
	}
	if err := json.Unmarshal([]byte(input), &fields); err != nil {
		return ""
	}
	for _, candidate := range []string{fields.Query, fields.Keyword, fields.Handle} {
		if trimmed := strings.TrimSpace(candidate); trimmed != "" {
			return trimmed
		}
	}
	return ""
}
