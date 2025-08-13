package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"sort"
	"strings"

	"woraprat/vector-search/internal/searchutil"

	openai "github.com/sashabaranov/go-openai"
)

func main() {
	dataPath := flag.String("data", "n8n.news_update_20250808.embedded.json", "path to embedded JSON array")
	query := flag.String("q", "ai model news", "search query")
	model := flag.String("model", "text-embedding-3-small", "OpenAI embedding model (must match dims)")
	topK := flag.Int("k", 5, "top K results")
	metric := flag.String("metric", "cosine", "vector comparison metric: cosine|dot|euclidean|manhattan|chebyshev|minkowski")
	minkowskiP := flag.Float64("p", 3, "Minkowski p parameter (used when metric=minkowski)")
	flag.Parse()

	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		log.Fatal("OPENAI_API_KEY is not set")
	}
	client := openai.NewClient(apiKey)

	items, err := searchutil.ReadJSONArray(*dataPath)
	if err != nil {
		log.Fatalf("read data: %v", err)
	}
	if len(items) == 0 {
		log.Fatal("no items in data")
	}

	req := openai.EmbeddingRequest{Model: openai.EmbeddingModel(*model), Input: []string{*query}}
	resp, err := client.CreateEmbeddings(context.Background(), req)
	if err != nil || len(resp.Data) == 0 {
		log.Fatalf("create query embedding: %v", err)
	}
	qv := resp.Data[0].Embedding

	type scored struct {
		idx   int
		score float64
	}
	scores := make([]scored, 0, len(items))
	for i, it := range items {
		embVal, ok := it["embedding"]
		if !ok {
			continue
		}
		vec, ok := searchutil.ToFloat32Slice(embVal)
		if !ok || len(vec) == 0 {
			continue
		}
		var s float64
		switch strings.ToLower(*metric) {
		case "cosine":
			s = searchutil.CosineSimilarity(qv, vec)
		case "dot", "ip", "inner", "inner_product":
			s = searchutil.DotProduct(qv, vec)
		case "euclidean", "l2":
			// Use negative distance so higher is better
			s = -searchutil.L2Distance(qv, vec)
		case "manhattan", "l1":
			s = -searchutil.L1Distance(qv, vec)
		case "chebyshev", "linf", "l_inf":
			s = -searchutil.LInfDistance(qv, vec)
		case "minkowski":
			s = -searchutil.MinkowskiDistance(qv, vec, *minkowskiP)
		default:
			s = searchutil.CosineSimilarity(qv, vec)
		}
		scores = append(scores, scored{idx: i, score: s})
	}
	sort.Slice(scores, func(i, j int) bool { return scores[i].score > scores[j].score })
	if *topK > len(scores) {
		*topK = len(scores)
	}

	for i := 0; i < *topK; i++ {
		sc := scores[i]
		it := items[sc.idx]
		title := searchutil.GetNestedString(it, "metadata", "title")
		link := searchutil.GetNestedString(it, "metadata", "link")
		if link == "" {
			if s, ok := it["link"].(string); ok {
				link = s
			}
		}
		page := searchutil.GetNestedString(it, "pageContent")
		snippet := page
		if len(snippet) > 160 {
			snippet = snippet[:160] + "..."
		}
		fmt.Printf("%d) score=%.4f | %s\n   %s\n   %s\n\n", i+1, sc.score, title, link, strings.ReplaceAll(snippet, "\n", " "))
	}
}
