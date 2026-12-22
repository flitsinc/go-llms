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

// freeBreakpoints is how many more breakpoints a request with used ones
// accepts.
func (m *Model) freeBreakpoints(used int) int {
	if _, ok := m.customPayloadValues["cache_control"]; ok {
		// Top-level automatic caching places a breakpoint of its own.
		used++
	}
	return maxCacheBreakpoints - used
}

// toolsCacheControl is the marker [Model.WithToolsCacheBreakpoint] puts on
// the last tool: a copy of the first cache_control in system and messages,
// or nil when they have none or the request has no breakpoint left.
func (m *Model) toolsCacheControl(system contentList, messages []message) *CacheControl {
	marked := append(breakpoints(message{Content: system}), breakpoints(messages...)...)
	if len(marked) == 0 || m.freeBreakpoints(len(marked)) < 1 {
		return nil
	}
	marker := *marked[0].CacheControl
	return &marker
}

// markSystemEnd puts a breakpoint at the end of the system prompt of a request
// that can compact (see [Model.WithContextCompaction]). After a compaction the
// prompt is the system prompt and a new summary, so the breakpoints in messages
// match nothing and the system prompt is read only up to its own last one.
//
// The marker copies the first one in messages, which caches the system prompt
// for that long anyway, so it adds no cache write. When the request and its
// tools leave no breakpoint free, that first one moves instead, if a later one
// still caches the messages.
func (m *Model) markSystemEnd(system contentList, messages []message) {
	inSystem, inMessages := breakpoints(message{Content: system}), breakpoints(messages...)
	if len(system) == 0 || system[len(system)-1].CacheControl != nil || len(inMessages) == 0 {
		return
	}
	free := m.freeBreakpoints(len(inSystem) + len(inMessages))
	if m.toolsCacheBreakpoint {
		free--
	}
	marker := *inMessages[0].CacheControl
	if free < 1 {
		if len(inMessages) == 1 {
			return
		}
		inMessages[0].CacheControl = nil
	}
	system[len(system)-1].CacheControl = &marker
}
