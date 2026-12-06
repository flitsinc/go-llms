package jsonscalar

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestString(t *testing.T) {
	cases := []struct {
		name string
		raw  string
		want string
	}{
		{name: "string", raw: `"rate_limit_exceeded"`, want: "rate_limit_exceeded"},
		{name: "integer keeps its digits", raw: `429`, want: "429"},
		{name: "large integer is not rounded", raw: `12345678901234567890`, want: "12345678901234567890"},
		{name: "null", raw: `null`, want: ""},
		{name: "absent", raw: ``, want: ""},
		{name: "object", raw: `{"code":1}`, want: ""},
		{name: "boolean", raw: `true`, want: ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, String(json.RawMessage(tc.raw)))
		})
	}
}
