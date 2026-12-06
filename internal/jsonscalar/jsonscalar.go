// Package jsonscalar reads loosely typed JSON scalars from provider error
// bodies, where the same field is a string on one gateway and a number on
// another.
package jsonscalar

import (
	"bytes"
	"encoding/json"
)

// String returns the text of a JSON string or number, and "" for anything
// else, including null and an absent field.
func String(raw json.RawMessage) string {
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
