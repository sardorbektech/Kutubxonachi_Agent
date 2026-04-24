"""
API Routes — health check and RAG query endpoint with streaming.
"""

import time
import json
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.api.schemas import QueryRequest, HealthResponse
from app.core.config import RAGType
from app.rag.naive_rag import stream_naive_rag
from app.rag.advanced_rag import stream_advanced_rag
from app.rag.graph_rag import stream_graph_rag
from app.rag.all_in_one_rag import stream_all_in_one_rag

router = APIRouter()

# Map each RAGType to its streaming generator function
_STREAM_REGISTRY = {
    RAGType.NAIVE: stream_naive_rag,
    RAGType.ADVANCED: stream_advanced_rag,
    RAGType.GRAPH: stream_graph_rag,
    RAGType.ALL_IN_ONE: stream_all_in_one_rag,
}


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return API health status."""
    return HealthResponse(status="ok", version="1.0.0")

from fastapi import APIRouter
from app.rag.graph_rag import run_graph_rag
from app.rag.naive_rag import run_naive_rag
from app.rag.advanced_rag import run_advanced_rag
from app.rag.all_in_one_rag import run_all_in_one_rag

router = APIRouter()

@router.get("/test-naive-rag", tags=["Testing"])
def ask(question: str):
    answer = run_naive_rag(question, verbose=True)
    return {"answer": answer}

@router.get("/test-advanced-rag", tags=["Testing"])
def ask(question: str):
    answer = run_advanced_rag(question, verbose=True)
    return {"answer": answer}

@router.get("/test-graph-rag", tags=["Testing"])
def ask(question: str):
    answer = run_graph_rag(question, verbose=True)
    return {"answer": answer}

@router.get("/test-all-in-one-rag", tags=["Testing"])
def ask(question: str):
    answer = run_all_in_one_rag(question, verbose=True)
    return {"answer": answer}


@router.post("/query", tags=["RAG"])
def query(request: QueryRequest) -> StreamingResponse:
    """
    Ask a question to the selected RAG system.

    The response is a **newline-delimited JSON stream**. Each line is a JSON object:

    - During streaming: `{"type": "token", "data": "<chunk>"}`
    - At the end: `{"type": "meta", "rag_type": "<name>", "response_time_seconds": <float>}`

    Parameters
    ----------
    request.question : str
        The question to answer.
    request.rag_type : RAGType
        Which RAG strategy to use. Defaults to `naive`.
    """
    stream_fn = _STREAM_REGISTRY.get(request.rag_type)
    if stream_fn is None:
        raise HTTPException(status_code=400, detail=f"Unknown rag_type: {request.rag_type}")

    def _event_generator():
        start_time = time.perf_counter()

        try:
            for token in stream_fn(request.question):
                payload = json.dumps({"type": "token", "data": token}, ensure_ascii=False)
                yield payload + "\n"
        except FileNotFoundError as exc:
            error_payload = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
            yield error_payload + "\n"
            return
        except Exception as exc:
            error_payload = json.dumps({"type": "error", "message": f"RAG error: {exc}"}, ensure_ascii=False)
            yield error_payload + "\n"
            return

        elapsed = round(time.perf_counter() - start_time, 3)
        meta_payload = json.dumps(
            {
                "type": "meta",
                "rag_type": request.rag_type.value,
                "response_time_seconds": elapsed,
            },
            ensure_ascii=False,
        )
        yield meta_payload + "\n"

    return StreamingResponse(
        _event_generator(),
        media_type="application/x-ndjson",
    )
