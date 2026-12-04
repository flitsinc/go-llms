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

// toolsCacheControl is the marker [Model.WithToolsCacheBreakpoint] puts on
// the last tool: a copy of the first cache_control in system and messages,
// or nil when they have none or the request has no breakpoint left.
func (m *Model) toolsCacheControl(system contentList, messages []message) *CacheControl {
	var first *CacheControl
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
