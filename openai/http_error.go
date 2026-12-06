package openai

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"

	"github.com/flitsinc/go-llms/llms"
)

type openAIError struct {
	Code     json.RawMessage     `json:"code"`
	Message  string              `json:"message"`
	Type     string              `json:"type"`
	Param    json.RawMessage     `json:"param"`
	Metadata openAIErrorMetadata `json:"metadata"`
}

type openAIErrorResponse struct {
	Error openAIError `json:"error"`
}

type openAIErrorMetadata struct {
	ProviderName string          `json:"provider_name"`
	ErrorType    string          `json:"error_type"`
	ProviderCode string          `json:"provider_code"`
	LimitSource  string          `json:"limit_source"`
	Raw          json.RawMessage `json:"raw"`
}

// httpError builds the shared error view from a gateway error object. Gateways
// send their normalized error code in metadata.error_type while the envelope
// "type" field is an older OpenAI-ism that is often absent; the normalized
// value fills it in so callers can switch on one field. Likewise
// metadata.provider_code is the upstream provider's own code and falls into
// RawErrorCode when the raw payload did not decode one.
func (e openAIError) httpError(statusCode int, status string) *llms.HTTPError {
	errType := e.Type
	if errType == "" {
		errType = e.Metadata.ErrorType
	}
	metadata := parseHTTPErrorMetadata(e.Metadata)
	if metadata.RawErrorCode == "" {
		metadata.RawErrorCode = e.Metadata.ProviderCode
	}
	return &llms.HTTPError{
		StatusCode: statusCode,
		Status:     status,
		ErrorCode:  rawJSONScalarString(e.Code),
		ErrorType:  errType,
		Param:      rawJSONScalarString(e.Param),
		Message:    e.Message,
		Metadata:   metadata,
	}
}

// streamChunkHTTPError converts a mid-stream error event into the same
// HTTPError a pre-stream error response produces. Gateways commit HTTP 200 as
// soon as a provider accepts a streaming request, so a later failure arrives as
// a chat.completion.chunk carrying a top-level "error" object whose code is
// the HTTP status the failure would have returned.
func streamChunkHTTPError(chunk *chatCompletionChunk) *llms.HTTPError {
	statusCode, _ := strconv.Atoi(rawJSONScalarString(chunk.Error.Code))
	status := fmt.Sprintf("%d %s", statusCode, http.StatusText(statusCode))
	httpErr := chunk.Error.httpError(statusCode, status)
	if httpErr.Metadata.ProviderName == "" {
		httpErr.Metadata.ProviderName = chunk.Provider
	}
	return httpErr
}

// err converts an error event. A WebSocket error event reports a refused
// request with the status it would have had over HTTP; it becomes the
// HTTPError an HTTP request returns, so callers classify both transports the
// same way. Without a status the event stays a plain error.
func (e *StreamError) err(status json.RawMessage) error {
	statusCode, _ := strconv.Atoi(rawJSONScalarString(status))
	if statusCode == 0 {
		return fmt.Errorf("stream error (%s): %s", e.Code, e.Message)
	}
	return &llms.HTTPError{
		StatusCode: statusCode,
		Status:     fmt.Sprintf("%d %s", statusCode, http.StatusText(statusCode)),
		ErrorCode:  e.Code,
		ErrorType:  e.Type,
		Param:      e.Param,
		Message:    e.Message,
	}
}

func parseHTTPError(resp *http.Response, bodyBytes []byte) (*llms.HTTPError, bool) {
	var openAIError openAIErrorResponse
	if jsonErr := json.Unmarshal(bodyBytes, &openAIError); jsonErr != nil || openAIError.Error.Message == "" {
		return nil, false
	}

	return openAIError.Error.httpError(resp.StatusCode, resp.Status), true
}

func parseHTTPErrorMetadata(metadata openAIErrorMetadata) llms.HTTPErrorMetadata {
	raw := normalizeRawError(metadata.Raw)
	httpMetadata := llms.HTTPErrorMetadata{
		ProviderName: metadata.ProviderName,
		Raw:          raw,
		LimitSource:  metadata.LimitSource,
	}
	populateRawErrorMetadata(raw, &httpMetadata)
	return httpMetadata
}

func normalizeRawError(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return nil
	}

	var rawString string
	if json.Unmarshal(raw, &rawString) == nil && json.Valid([]byte(rawString)) {
		return append(json.RawMessage(nil), []byte(rawString)...)
	}

	return append(json.RawMessage(nil), raw...)
}

func populateRawErrorMetadata(raw json.RawMessage, metadata *llms.HTTPErrorMetadata) {
	if len(raw) == 0 {
		return
	}

	// Gateways return raw upstream errors as plain strings, nested error objects, or flat objects.
	var rawMessage string
	if json.Unmarshal(raw, &rawMessage) == nil {
		metadata.RawErrorMessage = rawMessage
		return
	}

	upstream := decodeUpstreamError(raw)
	metadata.RawErrorCode = upstream.code
	metadata.RawErrorType = upstream.errorType
	metadata.RawErrorMessage = upstream.message
	metadata.RawErrorStatusCode = upstream.statusCode
}

type upstreamError struct {
	code       string
	message    string
	errorType  string
	statusCode int
}

// decodeUpstreamError reads a gateway's raw upstream error object. Its fields
// come either nested under "error" or flat on the object itself; the nested
// shape wins whenever it holds anything.
func decodeUpstreamError(raw json.RawMessage) upstreamError {
	var flat map[string]json.RawMessage
	if json.Unmarshal(raw, &flat) != nil {
		return upstreamError{}
	}

	var nested map[string]json.RawMessage
	if json.Unmarshal(flat["error"], &nested) == nil {
		if upstream := upstreamErrorFromFields(nested); upstream != (upstreamError{}) {
			return upstream
		}
	}

	return upstreamErrorFromFields(flat)
}

// upstreamErrorFromFields reads the fields one at a time rather than through a
// single struct because this body comes straight from whichever provider the
// gateway called, and its shape is not ours to assume. Decoding it as a struct
// meant one unexpected type failed the whole unmarshal and discarded every
// other field with it, which is how Google's errors lost the message that
// explained them.
func upstreamErrorFromFields(fields map[string]json.RawMessage) upstreamError {
	upstream := upstreamError{
		code:      rawJSONScalarString(fields["code"]),
		message:   rawJSONScalarString(fields["message"]),
		errorType: rawJSONScalarString(fields["type"]),
	}
	upstream.statusCode, _ = strconv.Atoi(rawJSONScalarString(fields["status_code"]))

	// "status" is the one genuinely ambiguous key: an HTTP code on most
	// gateways, and a canonical name such as "INVALID_ARGUMENT" on Google,
	// where it is the error's type rather than its code. Route it by what it
	// holds instead of forcing one reading on both.
	if status := rawJSONScalarString(fields["status"]); status != "" {
		if code, err := strconv.Atoi(status); err == nil {
			if upstream.statusCode == 0 {
				upstream.statusCode = code
			}
		} else if upstream.errorType == "" {
			upstream.errorType = status
		}
	}

	return upstream
}

func rawJSONScalarString(raw json.RawMessage) string {
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return ""
	}

	var stringValue string
	if json.Unmarshal(raw, &stringValue) == nil {
		return stringValue
	}

	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var numberValue json.Number
	if decoder.Decode(&numberValue) == nil {
		return numberValue.String()
	}

	return ""
}
