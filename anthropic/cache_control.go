package anthropic

import "github.com/flitsinc/go-llms/content"

// CacheControl is a prompt cache breakpoint: Anthropic caches the request up
// to and including the content block or tool that carries it.
// https://platform.claude.com/docs/en/build-with-claude/prompt-caching
type CacheControl struct {
	Type string `json:"type"`          // Cache control type, currently only "ephemeral"
	TTL  string `json:"ttl,omitempty"` // Time-to-live: "5m" (5 minutes) or "1h" (1 hour), defaults to "5m"
}

// maxCacheBreakpoints is how many cache_control markers Anthropic accepts in
// one request.
const maxCacheBreakpoints = 4

func cacheControlFromHint(hint *content.CacheHint) *CacheControl {
	cc := &CacheControl{Type: "ephemeral"}
	switch hint.Duration {
	case "short":
		cc.TTL = "5m"
	case "long":
		cc.TTL = "1h"
	}
	return cc
}

// breakpoints returns the blocks of messages that carry a cache_control.
func breakpoints(messages ...message) (marked []*contentItem) {
	for _, msg := range messages {
		for i := range msg.Content {
			if msg.Content[i].CacheControl != nil {
				marked = append(marked, &msg.Content[i])
			}
		}
	}
	return marked
}

// addBreakpoints adds the breakpoints the model's options ask for: first on the
// last tool ([Model.WithToolsCacheBreakpoint]), then at the end of the system
// prompt ([Model.WithContextCompaction]). Each copies the first hint after it,
// which caches that block for as long anyway, so it adds no cache write.
func (m *Model) addBreakpoints(tools []Tool, system contentList, messages []message) {
	inSystem, inMessages := breakpoints(message{Content: system}), breakpoints(messages...)
	hinted := append(inSystem, inMessages...)
	free := maxCacheBreakpoints - len(hinted)
	if _, ok := m.customPayloadValues["cache_control"]; ok {
		// Top-level automatic caching places a breakpoint of its own.
		free--
	}

	if m.toolsCacheBreakpoint && len(tools) > 0 && len(hinted) > 0 && free > 0 {
		tools[len(tools)-1].CacheControl = hinted[0].CacheControl
		free--
	}

	if m.contextCompaction == nil || len(system) == 0 || len(inMessages) == 0 {
		return
	}
	end, first := &system[len(system)-1], inMessages[0]
	switch {
	case end.CacheControl != nil:
		// The caller's own hint is there.
	case free > 0:
		end.CacheControl = first.CacheControl
	case len(inMessages) > 1:
		// The hints after it still cache the messages.
		end.CacheControl, first.CacheControl = first.CacheControl, nil
	}
}
