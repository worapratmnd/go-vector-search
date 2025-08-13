## go-vector-search

Minimal end-to-end example for embedding a JSON dataset with OpenAI and performing vector search with multiple similarity/distance metrics.

### Prerequisites
- Go 1.23+
- Set environment variable `OPENAI_API_KEY`

```bash
export OPENAI_API_KEY=sk-...
```

### Project layout
- `cmd/embed`: CLI to embed an input JSON array using an OpenAI embedding model
- `cmd/query`: CLI to load an embedded JSON array and search using a vector metric
- `internal/searchutil`: helpers (I/O, vector math)

### Data format
Both tools expect a JSON array of objects (items). The embed tool reads an array and writes the same array augmented with `embedding` and `embedding_model`. The query tool reads the augmented array.

A minimal item example:
```json
{
  "metadata": {
    "title": "Sample title",
    "link": "https://example.com/page"
  },
  "pageContent": "Full page text content goes here."
}
```
After embedding, each item will contain:
```json
{
  "embedding": [0.0123, -0.0456, ...],
  "embedding_model": "text-embedding-3-small"
}
```
Notes:
- `cmd/embed` builds the text to embed from `metadata.title` + two newlines + `pageContent`.
- `cmd/query` displays `metadata.title`, `metadata.link` (or `link` if present), and a snippet of `pageContent` (trimmed to 160 chars).

### Build
```bash
# From repo root
go build ./...

# Optional: build standalone binaries
mkdir -p bin
go build -o bin/embed ./cmd/embed
go build -o bin/query ./cmd/query
```

### Embedding data
```bash
# Basic usage
go run ./cmd/embed \
  -in n8n.news_update_20250808.json \
  -out n8n.news_update_20250808.embedded.json \
  -model text-embedding-3-small
```
Flags:
- `-in`: input JSON array path (no JSONL support)
- `-out`: output JSON path (array with embeddings added)
- `-model`: OpenAI embedding model (e.g., `text-embedding-3-small`)
- `-batch`: embedding batch size (default 64)
- `-force`: recompute even if `embedding` exists
- `-dry`: do not write output, just report

Behavior:
- Retries up to 5 times with backoff on transient API errors.
- Adds `embedding` and `embedding_model` to each item.

### Querying with multiple metrics
```bash
# Basic cosine search
go run ./cmd/query \
  -data n8n.news_update_20250808.embedded.json \
  -q "ai model news" \
  -model text-embedding-3-small \
  -k 5 \
  -metric cosine
```
Flags:
- `-data`: path to JSON array with `embedding`
- `-q`: natural language query string
- `-model`: embedding model (must match dimensions used for data)
- `-k`: top-K results (default 5)
- `-metric`: vector comparison metric (default `cosine`). Supported values:
  - `cosine`
  - `dot` (aliases: `ip`, `inner`, `inner_product`)
  - `euclidean` (alias: `l2`)
  - `manhattan` (alias: `l1`)
  - `chebyshev` (aliases: `linf`, `l_inf`)
  - `minkowski` (general Lp)
- `-p`: Minkowski p parameter (used only when `-metric=minkowski`, default 3)

Examples:
```bash
# Dot product
go run ./cmd/query -data n8n.news_update_20250808.embedded.json -q "vector db" -model text-embedding-3-small -metric dot

# Euclidean distance (higher score = closer; tool uses negative distance internally)
go run ./cmd/query -data n8n.news_update_20250808.embedded.json -q "vector db" -model text-embedding-3-small -metric euclidean

# Manhattan distance
go run ./cmd/query -data n8n.news_update_20250808.embedded.json -q "vector db" -model text-embedding-3-small -metric manhattan

# Chebyshev distance
go run ./cmd/query -data n8n.news_update_20250808.embedded.json -q "vector db" -model text-embedding-3-small -metric chebyshev

# Minkowski with p=4
go run ./cmd/query -data n8n.news_update_20250808.embedded.json -q "vector db" -model text-embedding-3-small -metric minkowski -p 4
```

Scoring convention:
- Similarities (`cosine`, `dot`) are used as-is (higher is better).
- Distances (`euclidean`, `manhattan`, `chebyshev`, `minkowski`) are negated so that higher is better for consistent sorting.

Important:
- Always use the same embedding model for queries as used for the dataset. Dimension mismatches will result in zero scores.

### Sample data
- `n8n.news_update_20250808.json`: example input array
- `n8n.news_update_20250808.embedded.json`: example output with embeddings (can be regenerated)
- `vector_sample_100.csv`, `vector_sample_100.jsonl`: sample vectors not directly consumed by the tools; included for reference.

### Troubleshooting
- `OPENAI_API_KEY is not set`: export your key in the current shell.
- Rate limits or timeouts during embedding: the embed tool retries with backoff; re-run if needed.
- No results returned: ensure items contain `embedding` arrays and the query `-model` matches the dataset model.
- Customizing the text used for embeddings: see `cmd/embed/main.go` in `makeTextsForEmbedding`.

### Notes
- For details on OpenAI embeddings, see the official docs: [OpenAI embeddings guide](https://platform.openai.com/docs/guides/embeddings).
