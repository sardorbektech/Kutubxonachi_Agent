
# schema.py
"""
API Request and Response Schemas
"""

from pydantic import BaseModel, Field
from app.core.config import RAGType

# from dataclasses import dataclass, field
# from typing import List, Optional

# @dataclass
# class Node:
#     id: str
#     type: str
#     description: Optional[str] = None

# @dataclass
# class Edge:
#     source: str
#     target: str
#     type: str
#     description: Optional[str] = None

# @dataclass
# class Graph:
#     nodes: List[Node] = field(default_factory=list)
#     edges: List[Edge] = field(default_factory=list)


from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Node:
    id: str
    type: str
    description: Optional[str] = None


@dataclass
class Edge:
    source: str
    target: str
    type: str
    description: Optional[str] = None


@dataclass
class Graph:
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The question to ask the RAG system")
    rag_type: RAGType = Field(default=RAGType.NAIVE, description="RAG strategy to use")


class HealthResponse(BaseModel):
    status: str
    version: str
