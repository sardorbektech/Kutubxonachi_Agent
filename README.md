# RAG API

A FastAPI backend that exposes a knowledge-base Q&A service backed by four RAG strategies. Answers are **streamed** token-by-token as newline-delimited JSON (NDJSON).

---

## Project structure

```
backend/
├── main.py                    # FastAPI app entry point
├── requirements.txt
└── app/
    ├── core/
    │   └── config.py          # Paths, model names, RAGType enum
    ├── api/
    │   ├── schemas.py         # Pydantic request / response models
    │   └── routes.py          # /health  and  /query  endpoints
    └── rag/
        ├── naive_rag.py       # Dense FAISS retrieval + stuff-chain
        ├── advanced_rag.py    # Multi-query, hybrid search, MMR, reranker
        ├── graph_rag.py       # Knowledge-graph entity search + BFS
        └── all_in_one_rag.py  # Parallel execution of all three + synthesis
```

---

## Prerequisites

| Requirement | Detail |
|-------------|--------|
| Python | 3.10 + |
| OpenAI API key | set as environment variable `OPENAI_API_KEY` |
| FAISS index | pre-built at `$DATA_BASE_PATH/vectors/faiss_naive_rag_index` |
| Graph pickle | pre-built at `$DATA_BASE_PATH/graph/extracted_graphs.pkl` |

---

## Setup

```bash
# 1. Clone / copy the project
cd rag_api

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set required environment variables
export OPENAI_API_KEY="sk-..."
export DATA_BASE_PATH="/data"    # default is /data; change if your data lives elsewhere
```

---

## Running the server

```bash
uvicorn main:app --host localhost --port 8000 --reload
```

Interactive docs are available at `http://localhost:8000/docs`.

---

## API endpoints

### `GET /health`

Returns the API health status.

**Response**
```json
{
  "status": "ok",
  "version": "1.0.0"
}
```

---

### `POST /query`

Ask a question. Returns a **streaming NDJSON** response.

**Request body**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `question` | `string` | required | The question to answer |
| `rag_type` | `string` | `"naive"` | RAG strategy: `naive` · `advanced` · `graph` · `all_in_one` |

```json
{
  "question": "Otabek kim edi?",
  "rag_type": "naive"
}
```

**Streamed response (NDJSON)**

Each line is a JSON object. Read lines until you see `"type": "meta"`.

```
{"type": "token", "data": "Otabek"}
{"type": "token", "data": " — roman"}
{"type": "token", "data": "ning bosh qahramoni..."}
...
{"type": "meta", "rag_type": "naive", "response_time_seconds": 1.842}
```

If an error occurs, a single error line is emitted instead of tokens:

```
{"type": "error", "message": "FAISS index not found: /data/vectors/faiss_naive_rag_index"}
```

---

## RAG strategies

| `rag_type` | Description |
|------------|-------------|
| `naive` | Dense FAISS retrieval → top-K chunks → LLM answer |
| `advanced` | Multi-query expansion → hybrid FAISS + BM25 → RRF fusion → MMR dedup → CrossEncoder reranking → LLM answer |
| `graph` | Entity extraction → scored knowledge-graph search → BFS expansion → LLM answer |
| `all_in_one` | All three RAGs run **in parallel** → low-quality answers filtered → single synthesized LLM answer |

---

## Example — curl

```bash
# Stream the answer (each line is a JSON object)
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Otabek kim edi?", "rag_type": "advanced"}' \
  | while IFS= read -r line; do echo "$line"; done
```

## Example — Python client

```python
import requests, json

response = requests.post(
    "http://localhost:8000/query",
    json={"question": "Otabek kim edi?", "rag_type": "naive"},
    stream=True,
)

full_answer = ""
for line in response.iter_lines():
    if not line:
        continue
    event = json.loads(line)
    if event["type"] == "token":
        print(event["data"], end="", flush=True)
        full_answer += event["data"]
    elif event["type"] == "meta":
        print(f"\n\nRAG: {event['rag_type']} | Time: {event['response_time_seconds']}s")
    elif event["type"] == "error":
        print(f"Error: {event['message']}")
```
