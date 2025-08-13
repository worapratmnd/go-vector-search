package searchutil

import (
	"encoding/json"
	"errors"
	"math"
	"os"
)

// NewsItem keeps a flexible JSON object for each row
type NewsItem map[string]interface{}

func GetNestedString(m map[string]interface{}, path ...string) string {
	var cur any = m
	for _, p := range path {
		mm, ok := cur.(map[string]interface{})
		if !ok {
			return ""
		}
		v, ok := mm[p]
		if !ok {
			return ""
		}
		cur = v
	}
	if s, ok := cur.(string); ok {
		return s
	}
	return ""
}

func SetNested(m map[string]interface{}, key string, value interface{}) {
	m[key] = value
}

func ToFloat32Slice(v any) ([]float32, bool) {
	switch s := v.(type) {
	case []float32:
		return s, true
	case []interface{}:
		out := make([]float32, 0, len(s))
		for _, x := range s {
			switch n := x.(type) {
			case float64:
				out = append(out, float32(n))
			case float32:
				out = append(out, n)
			case json.Number:
				f, err := n.Float64()
				if err != nil {
					return nil, false
				}
				out = append(out, float32(f))
			default:
				return nil, false
			}
		}
		return out, true
	default:
		return nil, false
	}
}

func ReadJSONArray(path string) ([]NewsItem, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	dec := json.NewDecoder(f)
	dec.UseNumber()
	// Expect an array
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if d, ok := tok.(json.Delim); !ok || d != '[' {
		return nil, errors.New("input JSON must be an array")
	}
	var items []NewsItem
	for dec.More() {
		var m NewsItem
		if err := dec.Decode(&m); err != nil {
			return nil, err
		}
		items = append(items, m)
	}
	// consume closing ]
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	return items, nil
}

func WriteJSON(path string, items []NewsItem) error {
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(items); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func CosineSimilarity(a, b []float32) float64 {
	if len(a) == 0 || len(b) == 0 || len(a) != len(b) {
		return 0
	}
	var dot float64
	var na float64
	var nb float64
	for i := 0; i < len(a); i++ {
		ai := float64(a[i])
		bi := float64(b[i])
		dot += ai * bi
		na += ai * ai
		nb += bi * bi
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// DotProduct returns the raw inner product of two vectors.
func DotProduct(a, b []float32) float64 {
	if len(a) == 0 || len(b) == 0 || len(a) != len(b) {
		return 0
	}
	var dot float64
	for i := 0; i < len(a); i++ {
		dot += float64(a[i]) * float64(b[i])
	}
	return dot
}

// L2Distance computes the Euclidean distance between two vectors.
func L2Distance(a, b []float32) float64 {
	if len(a) == 0 || len(b) == 0 || len(a) != len(b) {
		return 0
	}
	var sum float64
	for i := 0; i < len(a); i++ {
		d := float64(a[i]) - float64(b[i])
		sum += d * d
	}
	return math.Sqrt(sum)
}

// L1Distance computes the Manhattan distance between two vectors.
func L1Distance(a, b []float32) float64 {
	if len(a) == 0 || len(b) == 0 || len(a) != len(b) {
		return 0
	}
	var sum float64
	for i := 0; i < len(a); i++ {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		sum += d
	}
	return sum
}

// LInfDistance computes the Chebyshev distance (L-infinity norm).
func LInfDistance(a, b []float32) float64 {
	if len(a) == 0 || len(b) == 0 || len(a) != len(b) {
		return 0
	}
	var maxd float64
	for i := 0; i < len(a); i++ {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if d > maxd {
			maxd = d
		}
	}
	return maxd
}

// MinkowskiDistance computes the Lp distance for p > 0.
func MinkowskiDistance(a, b []float32, p float64) float64 {
	if len(a) == 0 || len(b) == 0 || len(a) != len(b) || p <= 0 {
		return 0
	}
	if p == 1 {
		return L1Distance(a, b)
	}
	if p == 2 {
		return L2Distance(a, b)
	}
	var sum float64
	for i := 0; i < len(a); i++ {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		sum += math.Pow(d, p)
	}
	return math.Pow(sum, 1.0/p)
}
