package openrouter

import "github.com/flitsinc/go-llms/openai"

// ResponsesEndpoint is OpenRouter's OpenAI Responses API endpoint.
const ResponsesEndpoint = "https://openrouter.ai/api/v1/responses"

// NewResponses returns an OpenAI Responses client for OpenRouter's
// /api/v1/responses endpoint. Unlike Chat Completions, it carries Responses
// output items as they are, so features such as server-side compaction keep
// their artifacts: an OpenAI model's encrypted compaction item comes back and
// is accepted on the next request (see
// https://openrouter.ai/docs/api/reference/responses/overview). Requests are
// checked against the image limits of the model's vendor (see ImageLimitsFor).
//
// The encrypted reasoning and compaction content an upstream returns is
// readable only by that upstream, and OpenRouter routes a request that carries
// it there: pass a "provider" routing object (WithCustomPayloadValue) whose
// upstreams can all replay it. Reasoning replays only to the endpoint host
// that produced it, but a compaction is not tied to an endpoint, so one made
// here and replayed to api.openai.com (or the reverse) is refused there as
// unreadable.
func NewResponses(apiKey, model string) *openai.ResponsesAPI {
	return openai.NewResponsesAPI(apiKey, model).
		WithEndpoint(ResponsesEndpoint, "OpenRouter").
		WithImageLimits(ImageLimitsFor(model))
}
