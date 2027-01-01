## Semantic search

Finds the chunks of your documents that are closest in meaning to a question, even
when they share no words. The query is embedded with the same Gemini model as the
documents and compared by cosine distance in PostgreSQL (pgvector). It returns
passages, not a generated answer.

Documents must be processed, chunked and embedded first.

```bash
curl -X POST http://localhost:8000/api/v1/search/semantic \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main findings?", "top_k": 5, "document_id": null}'
```

| Field | Rules |
|---|---|
| `query` | 1 to 2000 characters after trimming |
| `top_k` | 1 to 50, default 5 |
| `document_id` | Optional. Limits the search to one of your documents |

Response:

```json
{
  "query": "What are the main findings?",
  "results": [
    {
      "chunk_id": "<uuid>",
      "document_id": "<uuid>",
      "document_name": "research.pdf",
      "content": "...",
      "similarity": 0.71,
      "page_number": 3,
      "page_end": 4,
      "chunk_index": 2
    }
  ],
  "total": 1
}
```

`similarity` is `1 - cosine distance` (-1 to 1, higher is closer). It ranks results;
it is not a probability, and the nearest chunks are returned even when none is
relevant. `total` counts the returned results. `page_number` is `null` for DOCX and
TXT files.

Status codes: `404` unknown document, `422` invalid request, `502` embedding
provider failure, `503` missing embedding key or database failure.

## Hybrid search

Hybrid search runs two retrievals and merges their rankings.

| | Semantic | Keyword |
|---|---|---|
| Matches | Meaning, using Gemini embeddings and pgvector | Words, using PostgreSQL full-text search |
| Good at | Paraphrases and related concepts | Names, acronyms, identifiers, exact phrases |
| Weak at | Rare exact terms | Different wording |

**Keyword matching** uses the `english` configuration (stemming and stop words) on a
generated `content_tsv` column with a GIN index. A plain question matches chunks
containing any of its words; chunks matching the whole query rank first, then those
with more distinct words, then `ts_rank_cd`. Quotes (`"rank fusion"`), exclusions
(`-draft`) and `OR` are applied as written. Exclusions affect only the keyword side:
the semantic side can still return excluded words. Punctuation is not indexed, so
`C++` is searched as `c`, and full-text search has no typo tolerance.

**Reciprocal Rank Fusion** scores each chunk by its positions, not by the two
methods' incompatible scores:

    rrf_score = sum over methods of 1 / (k + rank)      rank starts at 1, k = 60

A chunk found by both methods usually beats one found by only one. `rrf_score` is
only for ordering: with two methods and `k = 60` it is at most about 0.0328. Each
method contributes up to 50 candidates (`HYBRID_CANDIDATES`, `RRF_K` in `.env`).

```bash
curl -X POST http://localhost:8000/api/v1/search/hybrid \
  -H "Content-Type: application/json" \
  -d '{"query": "How does GuardForge prevent prompt injection?", "top_k": 5}'
```

The request fields are the same as for semantic search. Response:

```json
{
  "query": "How does GuardForge prevent prompt injection?",
  "results": [
    {
      "chunk_id": "<uuid>",
      "document_id": "<uuid>",
      "document_name": "research.pdf",
      "content": "...",
      "rrf_score": 0.0325,
      "semantic_rank": 2,
      "keyword_rank": 1,
      "page_number": 2,
      "page_end": 3,
      "chunk_index": 1
    }
  ],
  "total": 1
}
```

A `null` rank means that method did not return the chunk. Chunks without embeddings
can still be found by keywords. If the embedding provider fails, the request returns
`502`; it does not silently fall back to keyword-only results.

## Migrations

```bash
uv run alembic upgrade head     # apply
uv run alembic current          # check the revision
```

## Running tests

Tests use a separate `researchiq_test` database and never call Gemini.

```bash
uv sync
docker compose up -d postgres
docker compose exec postgres createdb -U researchiq researchiq_test  # first time
uv run ruff check .
uv run pytest -q
```
