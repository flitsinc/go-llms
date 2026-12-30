package google

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/flitsinc/go-llms/content"
	"github.com/flitsinc/go-llms/llms"
)

// ThinkingLevel determines the depth of reasoning the model applies.
// This corresponds to the "Thinking Levels" feature in Gemini 3.
type ThinkingLevel string

const (
	ThinkingLevelMinimal ThinkingLevel = "MINIMAL"
	ThinkingLevelLow     ThinkingLevel = "LOW"
	ThinkingLevelMedium  ThinkingLevel = "MEDIUM"
	ThinkingLevelHigh    ThinkingLevel = "HIGH"
)

// MediaResolution determines the resolution of media content in the response.
type MediaResolution string

const (
	MediaResolutionLow    MediaResolution = "MEDIA_RESOLUTION_LOW"
	MediaResolutionMedium MediaResolution = "MEDIA_RESOLUTION_MEDIUM"
	MediaResolutionHigh   MediaResolution = "MEDIA_RESOLUTION_HIGH"
)

type errorResponse struct {
	Error struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
		Status  string `json:"status"`
	} `json:"error"`
}

type inlineData struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

type fileData struct {
	MimeType string `json:"mimeType"`
	FileURI  string `json:"fileUri"`
}

// partialFunctionArgument represents a single partial update to function call
// arguments, delivered when streamFunctionCallArguments is enabled.
//
// Per official Google docs, each partialArg contains:
// - jsonPath: A JSONPath string (e.g., "$.location", "$.location.latitude")
// - One of: numberValue, stringValue, boolValue, nullValue
// - willContinue: (optional) true if more string chunks are coming for this argument
type partialFunctionArgument struct {
	JSONPath string `json:"jsonPath,omitempty"`

	// Value fields - exactly one should be populated per the API spec.
	StringValue *string  `json:"stringValue,omitempty"` // Pointer to distinguish empty string from absent
	NumberValue *float64 `json:"numberValue,omitempty"`
	BoolValue   *bool    `json:"boolValue,omitempty"`
	NullValue   *bool    `json:"nullValue,omitempty"` // Presence indicates null value

	// WillContinue at the partialArg level indicates if more string chunks are
	// expected for this specific argument (only relevant for stringValue).
	WillContinue bool `json:"willContinue,omitempty"`
}

type functionCall struct {
	// ID is provided by some API versions for tracking parallel calls.
	// May be absent in streaming scenarios per official docs.
	ID string `json:"id,omitempty"`

	// Name appears on the first chunk of a function call.
	// Subsequent chunks in streaming may omit this field.
	Name string `json:"name,omitempty"`

	// Args contains the complete arguments (non-streaming or final snapshot).
	Args json.RawMessage `json:"args,omitempty"`

	// PartialArgs contains incremental argument updates when streaming is enabled.
	// Each entry specifies a JSON path and the value to set at that path.
	PartialArgs []partialFunctionArgument `json:"partialArgs,omitempty"`

	// WillContinue at the functionCall level indicates if more partialArgs chunks
	// are expected for this function call. When false or absent with an empty
	// functionCall object, the function call is complete.
	WillContinue *bool `json:"willContinue,omitempty"`
}

type functionResponse struct {
	ID       string          `json:"id,omitempty"`
	Name     string          `json:"name"`
	Response json.RawMessage `json:"response"`

	WillContinue *bool `json:"willContinue,omitempty"`
	// Scheduling: "SCHEDULING_UNSPECIFIED", "SILENT", "WHEN_IDLE", "INTERRUPT"
	Scheduling string `json:"scheduling,omitempty"`
}

type videoOffset struct {
	Seconds int `json:"seconds"`
	Nanos   int `json:"nanos"`
}

type videoMetadata struct {
	FPS         *float64    `json:"fps,omitempty"`
	StartOffset videoOffset `json:"startOffset"`
	EndOffset   videoOffset `json:"endOffset"`
}

type codeExecutionResult struct {
	// Outcome: "OUTCOME_UNSPECIFIED", "OUTCOME_OK", "OUTCOME_FAILED", "OUTCOME_DEADLINE_EXCEEDED"
	Outcome string `json:"outcome,omitempty"`
	Output  string `json:"output,omitempty"`
}

type executableCode struct {
	Code string `json:"code,omitempty"`
	// Language: "LANGUAGE_UNSPECIFIED", "PYTHON"
	Language string `json:"language,omitempty"`
}

type part struct {
	Text                *string              `json:"text,omitempty"`
	InlineData          *inlineData          `json:"inlineData,omitempty"`
	FileData            *fileData            `json:"fileData,omitempty"`
	FunctionCall        *functionCall        `json:"functionCall,omitempty"`
	FunctionResponse    *functionResponse    `json:"functionResponse,omitempty"`
	VideoMetadata       *videoMetadata       `json:"videoMetadata,omitempty"`
	Thought             bool                 `json:"thought,omitempty"`
	ThoughtSignature    string               `json:"thoughtSignature,omitempty"`
	CodeExecutionResult *codeExecutionResult `json:"codeExecutionResult,omitempty"`
	ExecutableCode      *executableCode      `json:"executableCode,omitempty"`
}

type parts []part

// mediaPart builds a Gemini part from a media URL (image/audio/video/document). Data URIs are
// sent as inlineData; public URLs go through fileData. Gemini uses the mime type to
// decide how to interpret the bytes, so image/audio/video all go through the same
// container with a different mime.
func mediaPart(url, mimeType string) (part, error) {
	if strings.HasPrefix(url, "data:") {
		parsedMime, data, ok := content.ParseDataURI(url)
		if !ok {
			return part{}, fmt.Errorf("unsupported data URI format %q", url)
		}
		return part{InlineData: &inlineData{parsedMime, data}}, nil
	}
	if mimeType == "" {
		mimeType = content.GuessMIMETypeFromURL(url)
	}
	return part{FileData: &fileData{MimeType: mimeType, FileURI: url}}, nil
}

func convertContent(c content.Content) (parts, error) {
	p := parts{}
	for _, item := range c {
		var pp part
		switch v := item.(type) {
		case *content.Text:
			text := v.Text
			pp.Text = &text
		case *content.ImageURL:
			var err error
			pp, err = mediaPart(v.URL, v.MimeType)
			if err != nil {
				return nil, err
			}
		case *content.AudioURL:
			var err error
			pp, err = mediaPart(v.URL, v.MimeType)
			if err != nil {
				return nil, err
			}
		case *content.VideoURL:
			var err error
			pp, err = mediaPart(v.URL, v.MimeType)
			if err != nil {
				return nil, err
			}
		case *content.DocumentURL:
			var err error
			pp, err = mediaPart(v.URL, v.MimeType)
			if err != nil {
				return nil, err
			}
		case *content.JSON:
			text := string(v.Data)
			pp.Text = &text
		case *content.Thought:
			// TODO: Decide if we ever want to send thoughts back to Google, they don't seem to care.
			thoughtText := v.Text
			pp.Text = &thoughtText
			pp.Thought = true
			pp.ThoughtSignature = v.Signature
		case *content.CacheHint:
			// Google has implicit caching; ignore.
			continue
		case *content.Compaction:
			return nil, fmt.Errorf("cannot replay %q compaction: %w", v.Provider, content.ErrForeignCompaction)
		default:
			return nil, fmt.Errorf("unsupported content item type %T", item)
		}
		p = append(p, pp)
	}
	return p, nil
}

func (p parts) MarshalJSON() ([]byte, error) {
	// Always marshal as an array for consistency.
	return json.Marshal([]part(p))
}

func (p *parts) UnmarshalJSON(data []byte) error {
	// Try to unmarshal data as a single part first.
	var pp part
	if err := json.Unmarshal(data, &pp); err == nil {
		*p = parts{pp}
		return nil
	}
	// If that failed, unmarshal it as an array of parts.
	var value []part
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	*p = parts(value)
	return nil
}

type message struct {
	Role  string `json:"role"`
	Parts parts  `json:"parts"`
}

// messagesFromLLM converts an llms.Message to the Google API message format.
// It may return multiple messages if the input is a tool result with auxiliary content.
func messagesFromLLM(m llms.Message) ([]message, error) {
	if m.Role == "tool" {
		var messagesToReturn []message
		var primaryResultJSON json.RawMessage
		var secondaryContent content.Content

		// Extract primary result (must be JSON) and potential secondary content.
		if len(m.Content) > 0 {
			textItem, isText := m.Content[0].(*content.Text)
			if jsonItem, ok := m.Content[0].(*content.JSON); ok {
				primaryResultJSON = jsonItem.Data
				if len(m.Content) > 1 {
					secondaryContent = m.Content[1:]
				}
			} else if isText && m.IsError {
				// Failed tool runs commonly carry their error as plain text;
				// encode it as the error payload rather than the placeholder.
				primaryResultJSON, _ = json.Marshal(textItem.Text)
				if len(m.Content) > 1 {
					secondaryContent = m.Content[1:]
				}
			} else {
				// If the first part isn't JSON, create an error response and treat all original content as secondary.
				errorData, _ := json.Marshal(map[string]string{"error": "Primary tool result must be JSON for Google Gemini"})
				primaryResultJSON = errorData
				secondaryContent = m.Content // All original content becomes secondary
			}
		} else {
			// Handle empty result content - send empty JSON object.
			primaryResultJSON = json.RawMessage("{}")
		}

		// Gemini expects function responses to reference the function name (not an arbitrary call ID).
		// If the tool name is missing, treat it as a programming error rather than silently falling back.
		// Prefer the tool's function name (ToolCallName). This must be present for Gemini.
		if m.ToolCallName == "" {
			return nil, fmt.Errorf("tool response missing function name")
		}

		// Create the primary tool/function response message. Gemini has no boolean
		// error flag; its documented convention is an "error" key in the response
		// object, so failed tool runs swap the "content" key for "error".
		resultKey := "content"
		if m.IsError {
			resultKey = "error"
		}
		responseWrapperJSON, err := json.Marshal(map[string]any{
			"name":    m.ToolCallName,
			resultKey: primaryResultJSON, // Note: primaryResultJSON is already marshaled JSON
		})
		if err != nil {
			return nil, fmt.Errorf("failed to marshal google function response wrapper: %w", err)
		}

		primaryMessage := message{
			Role: "user", // Gemini 3.x models only accept "user" and "model" roles.
			Parts: parts{
				{
					FunctionResponse: &functionResponse{
						Name:     m.ToolCallName, // Associate with the function call name
						Response: responseWrapperJSON,
					},
				},
			},
		}
		messagesToReturn = append(messagesToReturn, primaryMessage)

		// Handle additional content items (if any) by creating a secondary user message.
		if len(secondaryContent) > 0 {
			secondaryParts, err := convertContent(secondaryContent)
			if err != nil {
				return nil, err
			}
			if len(secondaryParts) > 0 { // Only add if there are convertible parts
				secondaryMessage := message{
					Role:  "user", // Faked user message for additional content
					Parts: secondaryParts,
				}
				messagesToReturn = append(messagesToReturn, secondaryMessage)
			}
		}
		return messagesToReturn, nil
	}

	// Handle regular messages (user, model/assistant)
	apiRole := m.Role
	if apiRole == "assistant" {
		apiRole = "model" // Google uses "model" for assistant role
	}

	apiParts, err := convertContent(m.Content)
	if err != nil {
		return nil, err
	}

	// Add function calls if the message is from the assistant/model
	if m.Role == "assistant" {
		for _, toolCall := range m.ToolCalls {
			// Ensure toolCall.Arguments is not nil before trying to use it
			args := json.RawMessage("{}") // Default to empty JSON object if nil
			if toolCall.Arguments != nil {
				args = toolCall.Arguments
			}

			var thoughtSignature string
			if sig, ok := toolCall.Metadata["google:thought_signature"]; ok {
				thoughtSignature = sig
			}

			apiParts = append(apiParts, part{
				FunctionCall: &functionCall{
					Name: toolCall.Name,
					Args: args,
				},
				ThoughtSignature: thoughtSignature,
			})
		}
	}

	// Only return a message if it has parts
	if len(apiParts) == 0 {
		return []message{}, nil
	}

	return []message{{
		Role:  apiRole,
		Parts: apiParts,
	}}, nil
}

type usageMetadata struct {
	PromptTokenCount     int `json:"promptTokenCount"`
	CandidatesTokenCount int `json:"candidatesTokenCount"`
	// ThoughtsTokenCount is the thinking the model did. Google bills it as
	// output but leaves it out of CandidatesTokenCount.
	ThoughtsTokenCount int `json:"thoughtsTokenCount"`
	TotalTokenCount    int `json:"totalTokenCount"`
}

type streamingResponse struct {
	Candidates    []candidate    `json:"candidates"`
	UsageMetadata *usageMetadata `json:"usageMetadata,omitempty"`
}

type candidate struct {
	Content       candidateContent `json:"content"`
	SafetyRatings []safetyRating   `json:"safetyRatings,omitempty"`
	FinishReason  string           `json:"finishReason,omitempty"`
}

type candidateContent struct {
	Role  string `json:"role"`
	Parts parts  `json:"parts"`
}

type safetyRating struct {
	Category         string  `json:"category"`
	Probability      string  `json:"probability"`
	ProbabilityScore float64 `json:"probabilityScore"`
	Severity         string  `json:"severity"`
	SeverityScore    float64 `json:"severityScore"`
}

// applyPartialArgsJSON merges partial argument updates into an existing JSON object.
// It supports simple top-level JSON paths like "$.field" or ".field" and appends
// string values to existing strings at that path.
//
// Per official Google docs, partialArgs contain jsonPath + one of:
// stringValue, numberValue, boolValue, nullValue
//
// This function is best-effort: if the current JSON is malformed or the path is
// too complex, it returns the original unchanged.
func applyPartialArgsJSON(current json.RawMessage, patches []partialFunctionArgument) (json.RawMessage, error) {
	if len(patches) == 0 {
		return current, nil
	}

	// Parse current args into a map
	var args map[string]any
	if err := json.Unmarshal(current, &args); err != nil {
		// If we can't parse as object, try to start fresh
		args = make(map[string]any)
	}

	for _, patch := range patches {
		// Parse the JSON path - support simple formats like "$.field", ".field", or "field"
		path := patch.JSONPath
		path = strings.TrimPrefix(path, "$")
		path = strings.TrimPrefix(path, ".")

		// For now, we only support single-level field names (no nested paths)
		// More complex paths like "$.foo.bar" or "$.items[0]" are not handled
		if path == "" || strings.ContainsAny(path, ".[") {
			continue
		}

		// Determine the value from the patch (per official docs: one of these fields)
		var newValue any
		var isString bool
		switch {
		case patch.StringValue != nil:
			newValue = *patch.StringValue
			isString = true
		case patch.NumberValue != nil:
			newValue = *patch.NumberValue
		case patch.BoolValue != nil:
			newValue = *patch.BoolValue
		case patch.NullValue != nil:
			newValue = nil
		default:
			// No value set - this can happen for "end of string" markers
			// where willContinue transitions from true to absent
			continue
		}

		// Get existing value and append/set
		existing, exists := args[path]
		if exists && isString {
			// If both are strings, append (streaming text scenario)
			if existingStr, ok := existing.(string); ok {
				args[path] = existingStr + newValue.(string)
				continue
			}
		}
		// Otherwise just set/overwrite
		args[path] = newValue
	}

	// Re-marshal the updated args
	return json.Marshal(args)
}
