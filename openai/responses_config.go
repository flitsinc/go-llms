package openai

import (
	"fmt"

	"github.com/flitsinc/go-llms/llms"
	"github.com/flitsinc/go-llms/tools"
)

// responsesConfig holds configuration fields shared by ResponsesAPI and
// WebSocketResponsesAPI. Both provider types embed this struct.
type responsesConfig struct {
	model             string
	temperature       float64
	topP              *float64
	maxOutputTokens   int
	topLogprobs       int
	reasoningEffort   Effort
	verbosity         Verbosity
	parallelToolCalls bool
	serviceTier       string
	store             bool
	truncation        string
	user              string
	metadata          map[string]string
	promptCacheKey    string
	// promptCacheBreakpoints sends each cache hint as a prompt cache
	// breakpoint (see ResponsesAPI.WithPromptCacheBreakpoints).
	promptCacheBreakpoints bool
	compaction             *ContextCompaction
	specialTools           []ResponseTool
	// strictTools controls whether function tools are sent with strict: true
	// and OpenAI strict-mode schema padding (see ResponsesAPI.WithStrictTools).
	strictTools bool
	// encryptedReasoningOnly omits reasoning items without replayable encrypted
	// content from this endpoint and clears sibling item IDs on that assistant
	// message (see ResponsesAPI.WithEncryptedReasoningOnly).
	encryptedReasoningOnly bool
	// imageLimitOverrides replace the image limits of the endpoint (see
	// WithImageLimits).
	imageLimitOverrides llms.ImageLimits
	// customPayloadValues are endpoint-specific payload fields (see
	// setCustomPayloadValue).
	customPayloadValues map[string]any
}

// newResponsesConfig returns the default Responses API configuration shared by
// NewResponsesAPI and NewWebSocketResponsesAPI.
func newResponsesConfig(model string) responsesConfig {
	return responsesConfig{
		model:             model,
		temperature:       1.0,
		parallelToolCalls: true,
		store:             true,
		strictTools:       true,
		truncation:        "disabled",
	}
}

// setCustomPayloadValue backs ResponsesAPI.WithCustomPayloadValue and
// WebSocketResponsesAPI.WithCustomPayloadValue.
func (c *responsesConfig) setCustomPayloadValue(key string, value any) {
	if c.customPayloadValues == nil {
		c.customPayloadValues = make(map[string]any)
	}
	c.customPayloadValues[key] = value
}

// buildResponsesPayload builds the API payload map from config fields, input,
// instructions, tools, and JSON output schema. Callers add transport-specific
// fields (e.g. "stream":true for SSE, "type":"response.create" for WS) and
// previousResponseID.
func (c *responsesConfig) buildResponsesPayload(
	input []ResponseInput,
	instructions string,
	toolbox *tools.Toolbox,
	jsonOutputSchema *tools.ValueSchema,
) (map[string]any, error) {
	payload := map[string]any{
		"model":               c.model,
		"temperature":         c.temperature,
		"parallel_tool_calls": c.parallelToolCalls,
		"store":               c.store,
		"truncation":          c.truncation,
	}

	if input != nil {
		payload["input"] = input
	}

	if c.topP != nil {
		payload["top_p"] = *c.topP
	}

	if instructions != "" {
		payload["instructions"] = instructions
	}

	if c.maxOutputTokens > 0 {
		payload["max_output_tokens"] = c.maxOutputTokens
	}

	if c.topLogprobs > 0 {
		payload["top_logprobs"] = c.topLogprobs
	}

	if c.reasoningEffort == "" {
		payload["reasoning"] = map[string]any{
			"summary": "auto",
		}
	} else {
		payload["reasoning"] = map[string]any{
			"effort":  c.reasoningEffort,
			"summary": "auto",
		}
	}

	// Ask for each reasoning item's encrypted content so the history can
	// replay reasoning with it. A reasoning item replayed by ID alone only
	// resolves in the organization that stored it, so that history breaks
	// when the API key moves to another organization.
	payload["include"] = []string{"reasoning.encrypted_content"}

	// Set up .text related settings.
	text := map[string]any{}

	if c.verbosity != "" {
		text["verbosity"] = c.verbosity
	}

	if jsonOutputSchema != nil {
		text["format"] = TextResponseFormat{
			Type:   "json_schema",
			Name:   "structured_output",
			Schema: jsonOutputSchema,
			Strict: true,
		}
	}

	if len(text) > 0 {
		payload["text"] = text
	}

	if c.serviceTier != "" {
		payload["service_tier"] = c.serviceTier
	}

	if c.user != "" {
		payload["user"] = c.user
	}

	if c.metadata != nil {
		payload["metadata"] = c.metadata
	}

	if c.compaction != nil {
		contextManagement, err := c.compaction.contextManagement()
		if err != nil {
			return nil, err
		}
		payload["context_management"] = contextManagement
	}

	if c.promptCacheKey != "" {
		payload["prompt_cache_key"] = c.promptCacheKey
	}

	for k, v := range c.customPayloadValues {
		payload[k] = v
	}

	if toolbox != nil || len(c.specialTools) > 0 {
		toolsArr, err := c.buildToolsArray(toolbox)
		if err != nil {
			return nil, err
		}
		if len(toolsArr) > 0 {
			payload["tools"] = toolsArr
			if toolbox != nil {
				tc, err := buildToolChoice(toolbox.Choice, toolsArr)
				if err != nil {
					return nil, err
				}
				payload["tool_choice"] = tc
			}
		}
	}

	return payload, nil
}

// ContextCompaction configures OpenAI Responses server-side compaction: once
// the rendered input reaches TriggerInputTokens, the API compacts the context
// and emits an encrypted "compaction" output item, surfaced as a
// content.Compaction in the assistant message, which replaces the history
// before it on later requests.
// https://developers.openai.com/api/docs/guides/compaction
type ContextCompaction struct {
	// TriggerInputTokens is the input size that triggers compaction
	// (compact_threshold). Required: the API documents no default.
	TriggerInputTokens int
}

func (c *ContextCompaction) contextManagement() ([]map[string]any, error) {
	if c.TriggerInputTokens <= 0 {
		return nil, fmt.Errorf("compaction requires a positive TriggerInputTokens, got %d", c.TriggerInputTokens)
	}
	return []map[string]any{{"type": "compaction", "compact_threshold": c.TriggerInputTokens}}, nil
}

// buildToolsArray converts specialTools and a toolbox into the JSON-serializable
// tool array used by the Responses API. Shared by both SSE and WebSocket.
func (c *responsesConfig) buildToolsArray(toolbox *tools.Toolbox) ([]any, error) {
	var toolsArr []any
	for _, t := range c.specialTools {
		toolsArr = append(toolsArr, t)
	}
	if toolbox == nil {
		return toolsArr, nil
	}
	for _, t := range toolbox.All() {
		switch g := t.Grammar().(type) {
		case tools.JSONGrammar:
			if schema := g.Schema(); schema != nil {
				toolsArr = append(toolsArr, FunctionTool{
					Type:        "function",
					Name:        schema.Name,
					Description: schema.Description,
					Parameters:  &schema.Parameters,
					Strict:      c.strictTools,
				})
			}
		case tools.TextGrammar:
			toolsArr = append(toolsArr, map[string]any{
				"type":        "custom",
				"name":        t.FuncName(),
				"description": t.Description(),
				"format":      map[string]any{"type": "text"},
			})
		case tools.LarkGrammar:
			toolsArr = append(toolsArr, map[string]any{
				"type":        "custom",
				"name":        t.FuncName(),
				"description": t.Description(),
				"format": map[string]any{
					"type":       "grammar",
					"definition": g.Definition,
					"syntax":     "lark",
				},
			})
		case tools.RegexGrammar:
			toolsArr = append(toolsArr, map[string]any{
				"type":        "custom",
				"name":        t.FuncName(),
				"description": t.Description(),
				"format": map[string]any{
					"type":       "grammar",
					"definition": g.Definition,
					"syntax":     "regex",
				},
			})
		default:
			return nil, fmt.Errorf("openai responses: unsupported tool grammar type %T", g)
		}
	}
	return toolsArr, nil
}

// buildToolChoice converts a tools.Choice into the appropriate tool_choice
// value for the Responses API.
func buildToolChoice(choice tools.Choice, toolsArr []any) (any, error) {
	switch choice.Mode {
	case tools.ChoiceAllowOnly:
		if len(choice.AllowedTools) == 0 {
			return "none", nil
		}
		if !anyToolExists(choice.AllowedTools, toolsArr) {
			return nil, fmt.Errorf("openai responses: no allowed tools found in toolbox")
		}
		var entries []any
		for _, n := range choice.AllowedTools {
			entries = append(entries, map[string]any{"type": declaredToolType(n, toolsArr), "name": n})
		}
		return AllowedToolsToolChoice{Type: "allowed_tools", Mode: "auto", Tools: entries}, nil

	case tools.ChoiceRequireOneOf:
		switch len(choice.AllowedTools) {
		case 0:
			return "none", nil
		case 1:
			name := choice.AllowedTools[0]
			if !anyToolExists([]string{name}, toolsArr) {
				return nil, fmt.Errorf("openai responses: required tool %q not found in toolbox", name)
			}
			return map[string]any{"type": declaredToolType(name, toolsArr), "name": name}, nil
		default:
			if !anyToolExists(choice.AllowedTools, toolsArr) {
				return nil, fmt.Errorf("openai responses: none of the required tools are present in toolbox")
			}
			var entries []any
			for _, n := range choice.AllowedTools {
				entries = append(entries, map[string]any{"type": declaredToolType(n, toolsArr), "name": n})
			}
			return AllowedToolsToolChoice{Type: "allowed_tools", Mode: "required", Tools: entries}, nil
		}

	default:
		return "auto", nil
	}
}

// declaredToolType resolves the wire type a named tool is declared with in
// toolsArr, so a forced or allow-listed tool_choice references custom
// (grammar/text) tools as {"type":"custom"} instead of mislabeling them as
// functions, which the API rejects. Unknown names default to "function",
// matching the previous behavior for hosted/special tools.
func declaredToolType(name string, toolsArr []any) string {
	for _, it := range toolsArr {
		switch v := it.(type) {
		case FunctionTool:
			if v.Name == name {
				return "function"
			}
		case map[string]any:
			if n, ok := v["name"].(string); ok && n == name {
				if typ, ok := v["type"].(string); ok && typ != "" {
					return typ
				}
			}
		}
	}
	return "function"
}

// anyToolExists checks whether at least one of the named tools exists in
// toolsArr.
func anyToolExists(names []string, toolsArr []any) bool {
	for _, n := range names {
		for _, it := range toolsArr {
			switch v := it.(type) {
			case FunctionTool:
				if v.Name == n {
					return true
				}
			case map[string]any:
				if name, ok := v["name"].(string); ok && name == n {
					return true
				}
			}
		}
	}
	return false
}
