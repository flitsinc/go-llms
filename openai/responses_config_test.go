package openai

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/flitsinc/go-llms/tools"
)

func TestBuildResponsesPayload_CustomPayloadValues(t *testing.T) {
	m := NewResponsesAPI("key", "gpt-5.4").
		WithThinking(EffortHigh).
		WithCustomPayloadValue("provider", map[string]any{"order": []string{"openai"}}).
		WithCustomPayloadValue("reasoning", map[string]any{"effort": "low"}).
		WithCustomPayloadValue("tools", []any{"replaced"})
	toolbox := tools.Box(tools.External("Echo", &tools.FunctionSchema{Name: "echo", Parameters: tools.ValueSchema{Type: "object"}}, func(tools.Runner, json.RawMessage) tools.Result {
		return tools.SuccessFromString("ok")
	}))
	payload, err := m.buildResponsesPayload(nil, "", toolbox, nil)
	require.NoError(t, err)

	raw, err := json.Marshal(map[string]any{"provider": payload["provider"], "reasoning": payload["reasoning"]})
	require.NoError(t, err)
	assert.JSONEq(t, `{"provider":{"order":["openai"]},"reasoning":{"effort":"low"}}`, string(raw), "a custom value replaces a configured field")
	declared, ok := payload["tools"].([]any)
	require.True(t, ok, "the toolbox's tools replace a custom tools value, got %T", payload["tools"])
	require.Len(t, declared, 1)
	assert.NotEqual(t, "replaced", declared[0])

	ws := NewWebSocketResponsesAPI("key", "gpt-5.4").WithCustomPayloadValue("provider", "pinned")
	payload, err = ws.buildResponsesPayload(nil, "", nil, nil)
	require.NoError(t, err)
	assert.Equal(t, "pinned", payload["provider"])
}
