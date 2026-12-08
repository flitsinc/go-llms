package openai

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
)

// responseFormat specifies the format the model must output.
type responseFormat struct {
	Type       string                `json:"type"`                  // e.g., "text", "json_object", "json_schema"
	JSONSchema *jsonSchemaDefinition `json:"json_schema,omitempty"` // Used when type is "json_schema"
}

// jsonSchemaDefinition defines the schema details for JSON schema response format.
type jsonSchemaDefinition struct {
	Name   string             `json:"name"`             // A name for the schema
	Schema *tools.ValueSchema `json:"schema"`           // The actual JSON schema
	Strict bool               `json:"strict,omitempty"` // Whether to strictly enforce the schema
}

type imageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail,omitempty"`
}

type inputAudio struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

type videoURL struct {
	URL string `json:"url"`
}

// filePart is a document in a "file" content part. FileData is a data URI;
// OpenRouter also takes a URL there.
type filePart struct {
	Filename string `json:"filename"`
	FileData string `json:"file_data"`
}

// CacheControl represents a cache control directive on a content part.
type CacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

// ContentPart represents a single part of a message's content array.
type ContentPart struct {
	Type         string        `json:"type"`
	Text         *string       `json:"text,omitempty"`
	ImageURL     *imageURL     `json:"image_url,omitempty"`
	InputAudio   *inputAudio   `json:"input_audio,omitempty"`
	VideoURL     *videoURL     `json:"video_url,omitempty"`
	File         *filePart     `json:"file,omitempty"`
	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

// ContentList is a list of content parts with custom JSON marshaling.
type ContentList []ContentPart

type chatMessageEncodingOptions struct {
	cacheControlPromptHints  bool
	assistantReasoningReplay bool
	// flatCustomTools mirrors ChatCompletionsAPI.flatCustomTools: the
	// endpoint forwards requests to the Responses API upstream, where
	// grammar-tool calls surface as function-shaped calls whose arguments
	// are the raw (non-JSON) tool input. Replay must pass those arguments
	// through verbatim; sanitizing them to "{}" would discard the input.
	flatCustomTools bool
}

// ConvertContent converts content.Content to a ContentList for the OpenAI API.
// CacheHint and Thought items are skipped by default.
func ConvertContent(c content.Content) ContentList {
	return ConvertContentWithOptions(c, chatMessageEncodingOptions{})
}

func convertContentWithOptions(c content.Content, opts chatMessageEncodingOptions) (ContentList, error) {
	cl := make(ContentList, 0, len(c))
	for _, item := range c {
		var cp ContentPart
		switch v := item.(type) {
		case *content.Text:
			cp.Type = "text"
			text := v.Text
			cp.Text = &text
		case *content.ImageURL:
			cp.Type = "image_url"
			cp.ImageURL = &imageURL{
				URL:    v.URL,
				Detail: "auto",
			}
		case *content.AudioURL:
			cp.Type = "input_audio"
			cp.InputAudio = inputAudioFromContent(v)
		case *content.VideoURL:
			cp.Type = "video_url"
			cp.VideoURL = &videoURL{URL: v.URL}
		case *content.DocumentURL:
			cp.Type = "file"
			cp.File = &filePart{Filename: documentFilename(v), FileData: v.URL}
		case *content.JSON:
			cp.Type = "text"
			text := string(v.Data)
			cp.Text = &text
		case *content.Thought:
			// Thoughts are encoded separately as reasoning_details when enabled.
			continue
		case *content.CacheHint:
			if opts.cacheControlPromptHints {
				if i := len(cl) - 1; i >= 0 {
					cl[i].CacheControl = cacheControlFromCacheHint(v)
				}
			}
			continue
		case *content.Compaction:
			return nil, fmt.Errorf("openai chat completions: cannot replay %q compaction: %w", v.Provider, content.ErrForeignCompaction)
		default:
			return nil, fmt.Errorf("openai chat completions: unsupported content item type %T", item)
		}
		cl = append(cl, cp)
	}
	return cl, nil
}

func inputAudioFromContent(item *content.AudioURL) *inputAudio {
	data := item.URL
	mimeType := item.MimeType
	if parsedMimeType, base64Data, ok := content.ParseDataURI(item.URL); ok {
		data = base64Data
		if mimeType == "" {
			mimeType = parsedMimeType
		}
	}
	if mimeType == "" {
		mimeType = content.ExtractMIMETypeFromURIOrURL(item.URL)
	}
	return &inputAudio{
		Data:   data,
		Format: audioFormatFromMIMEType(mimeType),
	}
}

func audioFormatFromMIMEType(mimeType string) string {
	mimeType = strings.ToLower(strings.TrimSpace(mimeType))
	if i := strings.IndexByte(mimeType, ';'); i >= 0 {
		mimeType = strings.TrimSpace(mimeType[:i])
	}
	switch mimeType {
	case "audio/mpeg", "audio/mp3":
		return "mp3"
	case "audio/wav", "audio/wave", "audio/x-wav", "audio/vnd.wave":
		return "wav"
	case "audio/aiff", "audio/x-aiff":
		return "aiff"
	case "audio/aac", "audio/aacp":
		return "aac"
	case "audio/ogg":
		return "ogg"
	case "audio/flac", "audio/x-flac":
		return "flac"
	case "audio/mp4", "audio/x-m4a":
		return "m4a"
	case "audio/l16":
		return "pcm16"
	case "audio/l24":
		return "pcm24"
	case "application/ogg":
		return "ogg"
	}
	if strings.HasPrefix(mimeType, "audio/") {
		format := strings.TrimPrefix(mimeType, "audio/")
		return strings.TrimPrefix(format, "x-")
	}
	return ""
}

// ConvertContentWithOptions converts content.Content to a ContentList for the
// OpenAI-compatible Chat Completions API, with optional provider-specific
// encodings such as cache_control on content parts.
func ConvertContentWithOptions(c content.Content, opts chatMessageEncodingOptions) ContentList {
	cl, err := convertContentWithOptions(c, opts)
	if err != nil {
		panic(err)
	}
	return cl
}

func (cl ContentList) MarshalJSON() ([]byte, error) {
	if len(cl) == 1 && cl[0].Type == "text" && cl[0].Text != nil && cl[0].CacheControl == nil {
		return json.Marshal(*cl[0].Text)
	}
	return json.Marshal([]ContentPart(cl))
}

func (cl *ContentList) UnmarshalJSON(data []byte) error {
	var text string
	if err := json.Unmarshal(data, &text); err == nil {
		*cl = ContentList{{Type: "text", Text: &text}}
		return nil
	}
	var value []ContentPart
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	*cl = ContentList(value)
	return nil
}

func cacheControlFromCacheHint(hint *content.CacheHint) *CacheControl {
	cc := &CacheControl{Type: "ephemeral"}
	if hint.Duration == "long" {
		cc.TTL = "1h"
	}
	return cc
}

// Message represents a chat message in the OpenAI API format.
type Message struct {
	Role             string            `json:"role"`
	Content          ContentList       `json:"content,omitempty"`
	ReasoningDetails []ReasoningDetail `json:"reasoning_details,omitempty"`
	ToolCalls        []toolCall        `json:"tool_calls,omitempty"`
	ToolCallID       string            `json:"tool_call_id,omitempty"`
}

// MessagesFromLLM converts an llms.Message to the OpenAI API message format.
// It may return multiple messages if the input is a tool result with auxiliary content.
func MessagesFromLLM(m llms.Message) []Message {
	return MessagesFromLLMWithOptions(m, chatMessageEncodingOptions{})
}

// MessagesFromLLMWithOptions converts an llms.Message to the OpenAI-compatible
// chat message format with optional provider-specific encodings.
func MessagesFromLLMWithOptions(m llms.Message, opts chatMessageEncodingOptions) []Message {
	messages, err := chatMessagesFromLLM([]llms.Message{m}, opts)
	if err != nil {
		panic(err)
	}
	return messages
}

// nonToolMessagesFromLLM converts a message of any role but "tool"
// (toolResultMessagesFromLLM converts those). It returns no message when
// nothing is left to send.
func nonToolMessagesFromLLM(m llms.Message, opts chatMessageEncodingOptions) ([]Message, error) {
	apiRole := m.Role
	apiContent, err := convertContentWithOptions(m.Content, opts)
	if err != nil {
		return nil, err
	}
	var reasoningDetails []ReasoningDetail
	if opts.assistantReasoningReplay && m.Role == "assistant" {
		reasoningDetails = reasoningDetailsFromContent(m.Content)
	}

	if len(apiContent) == 0 && len(m.ToolCalls) == 0 && len(reasoningDetails) == 0 {
		return []Message{}, nil
	}

	msg := Message{
		Role:             apiRole,
		Content:          apiContent,
		ReasoningDetails: reasoningDetails,
	}

	if m.Role == "assistant" && len(m.ToolCalls) > 0 {
		msg.ToolCalls = make([]toolCall, len(m.ToolCalls))
		for i, tc := range m.ToolCalls {
			typeHint := normalizeOpenAIToolType(tc.Metadata["openai:item_type"])
			switch typeHint {
			case "custom":
				input := string(tc.Arguments)
				msg.ToolCalls[i] = toolCall{
					ID:   tc.ID,
					Type: typeHint,
					Custom: &customToolCall{
						Name:  tc.Name,
						Input: optionalStringPointer(input),
					},
				}
			default:
				args := string(tc.Arguments)
				// Grammar-tool calls on flat-custom-tools endpoints carry raw
				// text arguments in function-shaped calls; keep them verbatim
				// (the upstream accepts them — it produced them). Elsewhere,
				// invalid JSON is sanitized as before.
				if !json.Valid([]byte(args)) && !opts.flatCustomTools {
					args = "{}"
				}
				msg.ToolCalls[i] = toolCall{
					ID:   tc.ID,
					Type: typeHint,
					Function: &toolCallFunction{
						Name:      tc.Name,
						Arguments: args,
					},
				}
			}
		}
	}

	return []Message{msg}, nil
}

func reasoningDetailsFromContent(c content.Content) []ReasoningDetail {
	var details []ReasoningDetail
	for _, item := range c {
		t, ok := item.(*content.Thought)
		if !ok {
			continue
		}
		detail := ReasoningDetail{
			ID:        t.ID,
			Signature: t.Signature,
		}
		if format := t.Metadata[reasoningFormatKey]; format != "" {
			detail.Format = format
		}
		if idx, ok := thoughtReasoningIndex(t); ok {
			detail.Index = &idx
		}
		switch {
		case t.Encrypted != "":
			detail.Type = "reasoning.encrypted"
			detail.Data = t.Encrypted
		case t.Summary:
			detail.Type = "reasoning.summary"
			detail.Summary = t.Text
		default:
			detail.Type = "reasoning.text"
			detail.Text = t.Text
		}
		if detail.Type != "" {
			details = append(details, detail)
		}
	}
	return details
}

func normalizeOpenAIToolType(metaType string) string {
	switch metaType {
	case "", "function", "function_call":
		return "function"
	case "custom", "custom_tool_call":
		return "custom"
	default:
		return metaType
	}
}

func optionalStringPointer(val string) *string {
	if val == "" {
		return nil
	}
	return &val
}

type toolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type toolCall struct {
	ID       string            `json:"id"`
	Type     string            `json:"type"`
	Function *toolCallFunction `json:"function,omitempty"`
	Custom   *customToolCall   `json:"custom,omitempty"`
}

type customToolCall struct {
	Name   string  `json:"name,omitempty"`
	Input  *string `json:"input,omitempty"`
	Output *string `json:"output,omitempty"`
}

type toolCallDelta struct {
	Index    int               `json:"index"`
	ID       string            `json:"id,omitempty"`
	Type     string            `json:"type,omitempty"`
	Function *toolCallFunction `json:"function,omitempty"`
	Custom   *customToolCall   `json:"custom,omitempty"`
}

func (t toolCallDelta) ToLLM() (llms.ToolCall, error) {
	metadata := make(map[string]string)
	if t.Type != "" {
		metadata["openai:item_type"] = t.Type
	}
	if t.Function != nil {
		if len(metadata) == 0 {
			metadata["openai:item_type"] = "function"
		}
		return llms.ToolCall{
			ID:        t.ID,
			Name:      t.Function.Name,
			Arguments: json.RawMessage(t.Function.Arguments),
			Metadata:  metadata,
		}, nil
	}
	if t.Custom != nil && t.Custom.Input != nil {
		if len(metadata) == 0 {
			metadata["openai:item_type"] = "custom"
		}
		return llms.ToolCall{
			ID:        t.ID,
			Name:      t.Custom.Name,
			Arguments: json.RawMessage([]byte(*t.Custom.Input)),
			Metadata:  metadata,
		}, nil
	}
	return llms.ToolCall{}, fmt.Errorf("malformed tool call delta with ID %q: both Function and Custom are nil or invalid", t.ID)
}

// ReasoningDetail represents a reasoning token entry from providers that stream
// thinking via the OpenAI-compatible format (e.g. OpenRouter).
type ReasoningDetail struct {
	Type      string `json:"type"`                // "reasoning.summary", "reasoning.text", or "reasoning.encrypted"
	ID        string `json:"id,omitempty"`        // stable identifier for replaying a logical reasoning block
	Summary   string `json:"summary,omitempty"`   // summary text for reasoning.summary blocks
	Text      string `json:"text,omitempty"`      // reasoning text (streamed per chunk)
	Data      string `json:"data,omitempty"`      // opaque encrypted reasoning token, replayed verbatim
	Signature string `json:"signature,omitempty"` // Anthropic signature (final chunk only)
	Format    string `json:"format,omitempty"`    // e.g. "anthropic-claude-v1"
	Index     *int   `json:"index,omitempty"`
}

type chatCompletionDelta struct {
	Role             string                     `json:"role,omitempty"`
	Content          *string                    `json:"content,omitempty"`
	Refusal          *string                    `json:"refusal,omitempty"`
	Reasoning        *string                    `json:"reasoning,omitempty"`
	ReasoningDetails []ReasoningDetail          `json:"reasoning_details,omitempty"`
	ToolCalls        []toolCallDelta            `json:"tool_calls,omitempty"`
	Annotations      []chatCompletionAnnotation `json:"annotations,omitempty"`
}

// chatCompletionAnnotation carries a citation for a provider-executed search.
// OpenRouter streams one url_citation per chunk while its server-side web
// search injects results into the model's context.
type chatCompletionAnnotation struct {
	Type        string `json:"type"`
	URLCitation struct {
		URL   string `json:"url"`
		Title string `json:"title"`
	} `json:"url_citation"`
}

type logprobsContent struct {
	Bytes       []int   `json:"bytes"`
	Logprob     float64 `json:"logprob"`
	Token       string  `json:"token"`
	TopLogprobs []struct {
		Bytes   []int   `json:"bytes"`
		Logprob float64 `json:"logprob"`
		Token   string  `json:"token"`
	} `json:"top_logprobs"`
}

type chatCompletionLogprobs struct {
	Content []logprobsContent `json:"content"`
	Refusal []logprobsContent `json:"refusal"`
}

type chatCompletionChoice struct {
	Index        int                     `json:"index"`
	Delta        chatCompletionDelta     `json:"delta"`
	FinishReason *string                 `json:"finish_reason"`
	Logprobs     *chatCompletionLogprobs `json:"logprobs"`
}

type chatCompletionChunk struct {
	ID                string                 `json:"id"`
	Object            string                 `json:"object"`
	Created           int64                  `json:"created"`
	Model             string                 `json:"model"`
	SystemFingerprint string                 `json:"system_fingerprint,omitempty"`
	ServiceTier       *string                `json:"service_tier,omitempty"`
	Choices           []chatCompletionChoice `json:"choices"`
	Usage             *usage                 `json:"usage,omitempty"`
	Obfuscation       string                 `json:"obfuscation,omitempty"`
	Provider          string                 `json:"provider,omitempty"`
	// Gateways report mid-stream failures as a chunk whose HTTP 200 was already
	// committed, carrying a top-level error object and finish_reason "error".
	Error *openAIError `json:"error,omitempty"`
}

type usage struct {
	CompletionTokens        int                     `json:"completion_tokens"`
	PromptTokens            int                     `json:"prompt_tokens"`
	TotalTokens             int                     `json:"total_tokens"`
	CompletionTokensDetails completionTokensDetails `json:"completion_tokens_details"`
	PromptTokensDetails     promptTokensDetails     `json:"prompt_tokens_details"`
}

type completionTokensDetails struct {
	AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
	AudioTokens              int `json:"audio_tokens"`
	ReasoningTokens          int `json:"reasoning_tokens"`
	RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
}

type promptTokensDetails struct {
	AudioTokens  int `json:"audio_tokens"`
	CachedTokens int `json:"cached_tokens"`
}

// hasLongCacheHint reports whether any content item in the given system prompt
// or messages contains a CacheHint with Duration "long". This is used to
// decide whether to set prompt_cache_retention:"24h" on OpenAI requests.
func hasLongCacheHint(systemPrompt content.Content, messages []llms.Message) bool {
	for _, item := range systemPrompt {
		if ch, ok := item.(*content.CacheHint); ok && ch.Duration == "long" {
			return true
		}
	}
	for _, msg := range messages {
		for _, item := range msg.Content {
			if ch, ok := item.(*content.CacheHint); ok && ch.Duration == "long" {
				return true
			}
		}
	}
	return false
}

// toolResultMessagesFromLLM converts a tool result. A `tool` message carries
// only text, so the result's first item becomes the tool message and any
// further content (an image, a file) comes back as a separate `user` message,
// or nil when there is none. The caller decides where that user message goes:
// chatMessagesFromLLM holds it until the batch's last tool message.
func toolResultMessagesFromLLM(m llms.Message, opts chatMessageEncodingOptions) (Message, *Message, error) {
	var primaryResultString string
	var secondaryContent content.Content
	var primaryCacheControl *CacheControl
	var primaryResultIsJSON bool
	if len(m.Content) > 0 {
		switch v := m.Content[0].(type) {
		case *content.Text:
			primaryResultString = v.Text
		case *content.JSON:
			primaryResultString = string(v.Data)
			primaryResultIsJSON = true
		case *content.ImageURL:
			primaryResultString = v.URL
		}

		if len(m.Content) > 1 {
			secondaryStart := 1
			if opts.cacheControlPromptHints {
				for secondaryStart < len(m.Content) {
					cacheHint, ok := m.Content[secondaryStart].(*content.CacheHint)
					if !ok {
						break
					}
					primaryCacheControl = cacheControlFromCacheHint(cacheHint)
					secondaryStart++
				}
			}
			secondaryContent = m.Content[secondaryStart:]
		}
	}

	if m.IsError {
		primaryResultString = errorWrappedToolOutput(primaryResultString, primaryResultIsJSON)
	}

	toolMessage := Message{
		Role:       "tool",
		Content:    ContentList{{Type: "text", Text: &primaryResultString, CacheControl: primaryCacheControl}},
		ToolCallID: m.ToolCallID,
	}
	if len(secondaryContent) == 0 {
		return toolMessage, nil, nil
	}
	secondaryAPIContent, err := convertContentWithOptions(secondaryContent, opts)
	if err != nil {
		return Message{}, nil, err
	}
	if len(secondaryAPIContent) == 0 {
		return toolMessage, nil, nil
	}
	return toolMessage, &Message{Role: "user", Content: secondaryAPIContent}, nil
}

// chatMessagesFromLLM converts a conversation. The user messages that carry a
// tool result's extra content wait until the run of tool messages they belong
// to ends, so one assistant turn's tool results stay together:
// assistant(calls), tool, tool, tool, user(image). Google behind OpenRouter
// refuses some interleaved orders with 400 invalid_request, for example tool,
// user(image), tool, tool, and accepts the grouped order (ISS-2164).
func chatMessagesFromLLM(messages []llms.Message, opts chatMessageEncodingOptions) ([]Message, error) {
	var apiMessages []Message
	var held []Message
	for _, msg := range messages {
		if msg.Role == "tool" {
			toolMessage, extraContent, err := toolResultMessagesFromLLM(msg, opts)
			if err != nil {
				return nil, err
			}
			apiMessages = append(apiMessages, toolMessage)
			if extraContent != nil {
				held = append(held, *extraContent)
			}
			continue
		}
		converted, err := nonToolMessagesFromLLM(msg, opts)
		if err != nil {
			return nil, err
		}
		if len(converted) == 0 {
			continue
		}
		apiMessages = appendHeldExtraContent(apiMessages, held)
		held = nil
		apiMessages = append(apiMessages, converted...)
	}
	return appendHeldExtraContent(apiMessages, held), nil
}

// appendHeldExtraContent appends a tool run's held extra-content messages
// after its last tool message. A prompt cache breakpoint on that tool message
// moves to the end of the held messages, so the cached prefix still covers the
// whole batch, images included, as it did when they sat between the results.
func appendHeldExtraContent(apiMessages []Message, held []Message) []Message {
	if len(held) == 0 {
		return apiMessages
	}
	lastTool := apiMessages[len(apiMessages)-1].Content
	lastHeld := held[len(held)-1].Content
	if breakpoint := lastTool[0].CacheControl; breakpoint != nil && lastHeld[len(lastHeld)-1].CacheControl == nil {
		lastTool[0].CacheControl = nil
		lastHeld[len(lastHeld)-1].CacheControl = breakpoint
	}
	return append(apiMessages, held...)
}
