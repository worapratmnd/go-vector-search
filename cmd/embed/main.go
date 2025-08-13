package main

import (
	"context"
	"flag"
	"log"
	"os"
	"sort"
	"strings"
	"time"

	"woraprat/vector-search/internal/searchutil"

	openai "github.com/sashabaranov/go-openai"
)

func makeTextsForEmbedding(items []searchutil.NewsItem) []string {
	texts := make([]string, 0, len(items))
	for _, it := range items {
		title := searchutil.GetNestedString(it, "metadata", "title")
		page := searchutil.GetNestedString(it, "pageContent")
		text := strings.TrimSpace(strings.Join([]string{title, page}, "\n\n"))
		texts = append(texts, text)
	}
	return texts
}

func embedBatch(ctx context.Context, client *openai.Client, model string, texts []string) ([][]float32, error) {
	req := openai.EmbeddingRequest{Model: openai.EmbeddingModel(model), Input: texts}
	resp, err := client.CreateEmbeddings(ctx, req)
	if err != nil {
		return nil, err
	}
	sort.Slice(resp.Data, func(i, j int) bool { return resp.Data[i].Index < resp.Data[j].Index })
	out := make([][]float32, len(resp.Data))
	for i, d := range resp.Data {
		out[i] = d.Embedding
	}
	return out, nil
}

func hasEmbedding(it searchutil.NewsItem) bool {
	if v, ok := it["embedding"]; ok {
		if arr, ok2 := searchutil.ToFloat32Slice(v); ok2 && len(arr) > 0 {
			return true
		}
	}
	return false
}

func main() {
	inPath := flag.String("in", "n8n.news_update_20250808.json", "input JSON array path")
	outPath := flag.String("out", "n8n.news_update_20250808.embedded.json", "output JSON path")
	model := flag.String("model", "text-embedding-3-small", "OpenAI embedding model")
	batchSize := flag.Int("batch", 64, "embedding batch size")
	force := flag.Bool("force", false, "recompute embeddings even if present")
	dryRun := flag.Bool("dry", false, "do not write output, just report")
	flag.Parse()

	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		log.Fatal("OPENAI_API_KEY is not set")
	}
	client := openai.NewClient(apiKey)

	log.Printf("Reading %s...", *inPath)
	items, err := searchutil.ReadJSONArray(*inPath)
	if err != nil {
		log.Fatalf("read input: %v", err)
	}
	if len(items) == 0 {
		log.Fatal("input has zero items")
	}

	type pending struct {
		idx  int
		item searchutil.NewsItem
	}
	pend := make([]pending, 0, len(items))
	for i, it := range items {
		if *force || !hasEmbedding(it) {
			pend = append(pend, pending{idx: i, item: it})
		}
	}
	log.Printf("Total: %d | To embed: %d | Using model: %s", len(items), len(pend), *model)
	if len(pend) == 0 {
		if !*dryRun {
			if err := searchutil.WriteJSON(*outPath, items); err != nil {
				log.Fatalf("write output: %v", err)
			}
			log.Printf("No embedding needed. Wrote output to %s", *outPath)
		} else {
			log.Printf("Dry run: nothing to do")
		}
		return
	}

	ctx := context.Background()
	for start := 0; start < len(pend); start += *batchSize {
		end := start + *batchSize
		if end > len(pend) {
			end = len(pend)
		}
		batch := pend[start:end]
		texts := make([]string, len(batch))
		for i, p := range batch {
			title := searchutil.GetNestedString(p.item, "metadata", "title")
			page := searchutil.GetNestedString(p.item, "pageContent")
			texts[i] = strings.TrimSpace(strings.Join([]string{title, page}, "\n\n"))
		}

		var embs [][]float32
		var err error
		for attempt := 0; attempt < 5; attempt++ {
			embs, err = embedBatch(ctx, client, *model, texts)
			if err == nil {
				break
			}
			wait := time.Duration(1+attempt*2) * time.Second
			log.Printf("batch %d-%d error: %v (retry in %s)", start, end, err, wait)
			time.Sleep(wait)
		}
		if err != nil {
			log.Fatalf("embedding failed after retries: %v", err)
		}

		for i, p := range batch {
			searchutil.SetNested(items[p.idx], "embedding", embs[i])
			searchutil.SetNested(items[p.idx], "embedding_model", *model)
		}
		log.Printf("Embedded %d/%d", end, len(pend))
	}

	if *dryRun {
		log.Printf("Dry run: skipping write")
		return
	}
	if err := searchutil.WriteJSON(*outPath, items); err != nil {
		log.Fatalf("write output: %v", err)
	}
	log.Printf("Wrote augmented JSON to %s", *outPath)
}
