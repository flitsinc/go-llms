package openai

import (
	"encoding/json"

	"github.com/flitsinc/go-llms/tools"
)

// errorWrappedToolOutput encodes a failed tool result for OpenAI APIs, which
// have no native error flag on tool outputs. The payload is wrapped in the
// conventional {"error": ...} JSON shape unless it is already a JSON object
// with a top-level "error" key (e.g. produced by tools.Error).
func errorWrappedToolOutput(output string, outputIsJSON bool) string {
	if outputIsJSON {
		var obj map[string]json.RawMessage
		if err := json.Unmarshal([]byte(output), &obj); err == nil {
			if _, ok := obj["error"]; ok {
				return output
			}
		}
		wrapped, _ := json.Marshal(map[string]json.RawMessage{"error": json.RawMessage(output)})
		return string(wrapped)
	}
	wrapped, _ := json.Marshal(map[string]string{"error": output})
	return string(wrapped)
}

type Effort string

const (
	// EffortNone disables reasoning entirely. The GPT-5.x reasoning
	// family (5.2, 5.4, 5.5, …) accepts it; the older o-series /
	// gpt-5 generation expose EffortMinimal as their lightest tier
	// instead. Which one a given model accepts is documented on its
	// model page; OpenAI returns a 400 if you send the wrong one.
	EffortNone    Effort = "none"
	EffortMinimal Effort = "minimal"
	EffortLow     Effort = "low"
	EffortMedium  Effort = "medium"
	EffortHigh    Effort = "high"
	EffortXHigh   Effort = "xhigh"
	// EffortMax is the highest reasoning tier on third-party OpenAI-compatible
	// endpoints that expose it (such as Meta Muse on Vertex AI). OpenAI's own
	// models cap at EffortXHigh and return a 400 on "max".
	EffortMax Effort = "max"
)

type Verbosity string

const (
	VerbosityLow    Verbosity = "low"
	VerbosityMedium Verbosity = "medium"
	VerbosityHigh   Verbosity = "high"
)

type Tool struct {
	Type     string                `json:"type"`
	Function *tools.FunctionSchema `json:"function,omitempty"`
	Custom   *CustomToolSchema     `json:"custom,omitempty"`

	// Flat Responses-style custom tool declaration, used instead of Custom
	// when the endpoint forwards the tools array to the Responses API (see
	// WithFlatCustomTools). Empty for nested declarations.
	Name        string         `json:"name,omitempty"`
	Description string         `json:"description,omitempty"`
	Format      map[string]any `json:"format,omitempty"`

	// Strict sends a function tool with `"strict": true` and its parameters
	// padded for strict mode (see WithStrictTools). Ignored for custom tools.
	Strict bool `json:"-"`
	// Declaration sends a function tool as this JSON function declaration
	// instead of Function (see WithDeclaredTools): the same JSON value, members
	// in the declared order, compacted, with HTML characters (and U+2028,
	// U+2029) escaped, as encoding/json writes a json.RawMessage. A tool with a
	// Declaration cannot also be Strict (ErrStrictDeclaredTools).
	Declaration json.RawMessage `json:"-"`
}

// MarshalJSON sends a function tool with a Declaration as that declaration,
// a Strict function tool strict with its parameters padded, and any other tool
// with its fields as they are.
func (t Tool) MarshalJSON() ([]byte, error) {
	type plain Tool
	if t.Declaration != nil {
		if t.Strict {
			return nil, ErrStrictDeclaredTools
		}
		return json.Marshal(struct {
			Type     string          `json:"type"`
			Function json.RawMessage `json:"function"`
		}{t.Type, t.Declaration})
	}
	if !t.Strict || t.Function == nil {
		return json.Marshal(plain(t))
	}
	return marshalStrictTool(plain(t), t.Function.Name)
}

type CustomToolSchema struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Format      map[string]any `json:"format,omitempty"`
}

// ChatToolChoice for Chat Completions API
// https://platform.openai.com/docs/guides/function-calling#additional-configurations
// Accepts: "none" | "auto" | {"type":"function","function":{"name":string}} | {"type":"tool","name":string}
type ChatToolChoice struct {
	Type     string              `json:"type"` // "function" or "tool"; for string modes, send string directly
	Function *ChatToolChoiceFunc `json:"function,omitempty"`
	Name     string              `json:"name,omitempty"`
}

type ChatToolChoiceFunc struct {
	Name string `json:"name"`
}

type ChatAllowedToolsChoice struct {
	Type  string            `json:"type"` // "allowed_tools"
	Mode  string            `json:"mode"` // "auto" | "required"
	Tools []ChatAllowedTool `json:"tools"`
}

type ChatAllowedTool struct {
	Type     string                 `json:"type"` // "function" | "custom"
	Function *ChatAllowedToolFunc   `json:"function,omitempty"`
	Custom   *ChatAllowedToolCustom `json:"custom,omitempty"`
	// Name is the flat Responses-style reference used for custom tools when
	// the endpoint forwards tool_choice to the Responses API.
	Name string `json:"name,omitempty"`
}

type ChatAllowedToolFunc struct {
	Name string `json:"name"`
}

type ChatAllowedToolCustom struct {
	Name string `json:"name"`
}
