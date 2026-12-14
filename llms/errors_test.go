package llms

import (
	"testing"
)

func TestIsRequestTooLarge(t *testing.T) {
	tests := []struct {
		name string
		err  HTTPError
		want bool
	}{
		{
			name: "HTTP 413",
			err:  HTTPError{StatusCode: 413, Status: "413 Request Entity Too Large"},
			want: true,
		},
		{
			name: "upstream 413 via gateway",
			err: HTTPError{
				StatusCode: 400,
				Metadata:   HTTPErrorMetadata{RawErrorStatusCode: 413},
			},
			want: true,
		},
		{
			name: "OpenAI context_length_exceeded code",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "context_length_exceeded",
				Message:    "This model's maximum context length is 128000 tokens.",
			},
			want: true,
		},
		{
			name: "upstream context_length_exceeded via gateway",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Metadata:   HTTPErrorMetadata{RawErrorCode: "context_length_exceeded"},
			},
			want: true,
		},
		{
			name: "Anthropic prompt too long via OpenRouter metadata",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					ProviderName:    "Anthropic",
					RawErrorType:    "invalid_request_error",
					RawErrorMessage: "prompt is too long: 1203058 tokens > 1000000 maximum",
				},
			},
			want: true,
		},
		{
			name: "Anthropic prompt too long in top-level message",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Message:    "prompt is too long: 202812 tokens > 200000 maximum",
			},
			want: true,
		},
		{
			name: "OpenRouter maximum context length in top-level message",
			err: HTTPError{
				StatusCode: 400,
				Message:    "This endpoint's maximum context length is 200000 tokens. However, you requested about 200146 tokens.",
			},
			want: true,
		},
		{
			name: "OpenRouter payload_too_large error_type",
			err: HTTPError{
				StatusCode: 413,
				ErrorCode:  "413",
				ErrorType:  "payload_too_large",
			},
			want: true,
		},
		{
			name: "OpenRouter payload_too_large error_type without HTTP 413",
			err: HTTPError{
				ErrorType: "payload_too_large",
			},
			want: true,
		},
		{
			name: "Anthropic request_too_large type",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "request_too_large",
			},
			want: true,
		},
		{
			name: "Anthropic request_too_large via upstream raw error",
			err: HTTPError{
				StatusCode: 400,
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					ProviderName: "Claude Platform on AWS",
					RawErrorType: "request_too_large",
				},
			},
			want: true,
		},
		{
			name: "Anthropic request_too_large via upstream provider code",
			err: HTTPError{
				StatusCode: 400,
				Metadata:   HTTPErrorMetadata{RawErrorCode: "request_too_large"},
			},
			want: true,
		},
		{
			name: "Gemini token limit via OpenRouter metadata",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					ProviderName:    "Google AI Studio",
					RawErrorCode:    "400",
					RawErrorType:    "INVALID_ARGUMENT",
					RawErrorMessage: "The input token count exceeds the maximum number of tokens allowed 1048576.",
				},
			},
			want: true,
		},
		{
			name: "Gemini token limit from the Gemini API",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "INVALID_ARGUMENT",
				Message:    "The input token count (1204111) exceeds the maximum number of tokens allowed (1048576).",
			},
			want: true,
		},
		{
			// Gemini refuses an unsupported file type with the same status and
			// codes as a token overflow, so the status alone must not count.
			name: "Gemini unsupported MIME type via OpenRouter metadata",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					ProviderName:    "Google AI Studio",
					RawErrorCode:    "400",
					RawErrorType:    "INVALID_ARGUMENT",
					RawErrorMessage: "Unsupported mime type: application/zip in contents.inline_data. Only image/*, text/*, video/*, audio/*, and document MIME types are supported.",
				},
			},
			want: false,
		},
		{
			name: "unrelated 400 error",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				ErrorType:  "invalid_request_error",
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					RawErrorType:    "invalid_request_error",
					RawErrorMessage: "messages.56.content.1: each tool_use must have a single result",
				},
			},
			want: false,
		},
		{
			name: "rate limit error",
			err: HTTPError{
				StatusCode: 429,
				ErrorType:  "rate_limit_error",
				Message:    "Rate limit exceeded",
			},
			want: false,
		},
		{
			name: "generic 500 error",
			err: HTTPError{
				StatusCode: 500,
				Message:    "Internal server error",
			},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.err.IsRequestTooLarge(); got != tt.want {
				t.Errorf("IsRequestTooLarge() = %v, want %v", got, tt.want)
			}
		})
	}
}

// Compaction checkpoint refusals. The messages are the ones the providers
// returned live (2026-10-04).
func TestIsReplayRejected_Compaction(t *testing.T) {
	tests := []struct {
		name string
		err  HTTPError
		want bool
	}{
		{
			name: "OpenAI cannot decrypt the checkpoint",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "invalid_encrypted_content",
				ErrorType:  "invalid_request_error",
				Message:    "The encrypted content for item cmp_0000000000000000 could not be verified. Reason: Encrypted content could not be decrypted or parsed.",
			},
			want: true,
		},
		{
			name: "upstream invalid_encrypted_content via gateway",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Metadata:   HTTPErrorMetadata{RawErrorCode: "invalid_encrypted_content"},
			},
			want: true,
		},
		{
			name: "upstream that does not know the block",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "messages.1.content.0: Input tag 'compaction' found using 'type' does not match any of the expected tags: 'text', 'thinking', 'tool_use'",
			},
			want: true,
		},
		{
			// The compaction setting, not the checkpoint: dropping the
			// checkpoint cannot fix the request.
			name: "Anthropic model without the compaction strategy",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "'claude-haiku-4-5-20251001' does not support the 'compact_20260112' context management strategy.",
			},
			want: false,
		},
		{
			name: "Anthropic rejected compaction setting",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "context_management.edits.0.trigger.value: Input should be greater than or equal to 50000",
			},
			want: false,
		},
		{
			name: "Anthropic empty compaction block",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "messages.1.content.0.compaction.content: content cannot be empty",
			},
			want: true,
		},
		{
			name: "Anthropic rejection relayed in gateway metadata",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					ProviderName:    "Anthropic",
					RawErrorType:    "invalid_request_error",
					RawErrorMessage: "messages.1.content.0: `compaction` blocks require a `compact_20260112` strategy in `context_management.edits`.",
				},
			},
			want: true,
		},
		{
			name: "unrelated invalid request",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "messages.1.content.0.tool_use.input: Input should be a valid dictionary",
			},
			want: false,
		},
		{
			name: "compaction mentioned outside a 400",
			err: HTTPError{
				StatusCode: 500,
				ErrorType:  "api_error",
				Message:    "compaction failed",
			},
			want: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.err.IsReplayRejected(); got != tt.want {
				t.Errorf("IsReplayRejected() = %v, want %v", got, tt.want)
			}
		})
	}
}

// Reasoning and item refusals. The shapes are the ones OpenAI returned live
// (2026-10-05).
func TestIsReplayRejected_Reasoning(t *testing.T) {
	tests := []struct {
		name string
		err  HTTPError
		want bool
	}{
		{
			name: "OpenAI cannot find a replayed reasoning item",
			err: HTTPError{
				StatusCode: 404,
				ErrorType:  "invalid_request_error",
				Param:      "input",
				Message:    "Item with id 'rs_0000000000000000' not found.",
			},
			want: true,
		},
		{
			name: "OpenAI cannot decrypt a replayed reasoning blob",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "invalid_encrypted_content",
				ErrorType:  "invalid_request_error",
				Message:    "The encrypted content gAAA...xxxx could not be verified. Reason: Encrypted content could not be decrypted or parsed.",
			},
			want: true,
		},
		{
			name: "Vertex AI rejects a replayed reasoning item",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "invalid_reasoning_replay",
				ErrorType:  "invalid_request_error",
				Message:    "Reasoning input must contain only encrypted_content.",
			},
			want: true,
		},
		{
			name: "Vertex AI invalid_reasoning_replay via gateway",
			err: HTTPError{
				StatusCode: 400,
				Metadata:   HTTPErrorMetadata{RawErrorCode: "invalid_reasoning_replay"},
			},
			want: true,
		},
		{
			name: "Anthropic rejected a compaction block",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "messages.1.content.0.compaction.content: content cannot be empty",
			},
			want: true,
		},
		{
			// Chaining is the WebSocket provider's concern, not a replayed item.
			name: "previous response not found",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "previous_response_not_found",
				ErrorType:  "invalid_request_error",
				Param:      "previous_response_id",
				Message:    "Previous response with id 'resp_0000000000000000' not found.",
			},
			want: false,
		},
		{
			name: "404 pointing at another parameter",
			err: HTTPError{
				StatusCode: 404,
				ErrorType:  "invalid_request_error",
				Param:      "model",
				Message:    "The model 'gpt-0' does not exist or you do not have access to it.",
			},
			want: false,
		},
		{
			name: "invalid input that is not a missing item",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "invalid_value",
				ErrorType:  "invalid_request_error",
				Param:      "input",
				Message:    "Invalid value: 'foo'.",
			},
			want: false,
		},
		{
			name: "404 without a parameter",
			err: HTTPError{
				StatusCode: 404,
				ErrorType:  "invalid_request_error",
				Message:    "Not found.",
			},
			want: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.err.IsReplayRejected(); got != tt.want {
				t.Errorf("IsReplayRejected() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestIsTooManyImages(t *testing.T) {
	tests := []struct {
		name string
		err  HTTPError
		want bool
	}{
		{
			name: "Anthropic count refusal for a 200k-token model",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "Too much media: 0 document pages + 101 images > 100",
			},
			want: true,
		},
		{
			name: "Anthropic count refusal for a 1M-token model",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "too many images and documents: 601 + 0 > 600",
			},
			want: true,
		},
		{
			name: "many-image dimension refusal",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "messages.0.content.0.image.source.base64.data: At least one of the image dimensions exceed max allowed size for many-image requests: 3000 pixels",
			},
			want: true,
		},
		{
			name: "Bedrock count refusal relayed by OpenRouter Chat Completions",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					ProviderName:    "Amazon Bedrock",
					RawErrorMessage: "Too much media: 0 document pages + 101 images > 100",
				},
			},
			want: true,
		},
		{
			name: "Gemini count refusal on Vertex AI relayed by OpenRouter",
			err: HTTPError{
				StatusCode: 400,
				ErrorCode:  "400",
				Message:    "Provider returned error",
				Metadata: HTTPErrorMetadata{
					ProviderName:       "Google",
					RawErrorStatusCode: 400,
					RawErrorMessage:    "Unable to submit request because it has 3001 image files but the model only supports up to 3000. Learn more: https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/gemini",
				},
			},
			want: true,
		},
		{
			name: "single image over the dimension limit is not about the image count",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "messages.0.content.0.image.source.base64.data: At least one of the image dimensions exceed max allowed size: 8000 pixels",
			},
			want: false,
		},
		{
			name: "single image over the size limit is not about the image count",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "messages.0.content.0.image.source.base64: image exceeds 10 MB maximum: 10503224 bytes > 10485760 bytes",
			},
			want: false,
		},
		{
			name: "prompt too long",
			err: HTTPError{
				StatusCode: 400,
				ErrorType:  "invalid_request_error",
				Message:    "prompt is too long: 1203058 tokens > 1000000 maximum",
			},
			want: false,
		},
		{
			name: "refusal text on a status that is not a request refusal",
			err: HTTPError{
				StatusCode: 500,
				Message:    "Too much media: 0 document pages + 101 images > 100",
			},
			want: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.err.IsTooManyImages(); got != tt.want {
				t.Errorf("IsTooManyImages() = %v, want %v", got, tt.want)
			}
		})
	}
}
