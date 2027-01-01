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

## Running tests

Tests use a separate `researchiq_test` database and never call Gemini.

```bash
uv sync
docker compose up -d postgres
docker compose exec postgres createdb -U researchiq researchiq_test  # first time
uv run ruff check .
uv run pytest -q
```
