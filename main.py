"""
RAG API - FastAPI Application Entry Point
"""

from fastapi import FastAPI
from app.api.routes import router

from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="RAG API",
    description="Knowledge Base Question Answering with multiple RAG strategies",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type"],
)

app.include_router(router)
