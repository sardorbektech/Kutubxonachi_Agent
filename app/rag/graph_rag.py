# #graph_rag.py
# """
# Graph RAG — entity extraction, scored graph search, BFS expansion,
# and context-aware answer generation from a pre-built knowledge graph.
# """

# import os
# import re
# import pickle
# from collections import defaultdict, deque
# from dataclasses import dataclass, field
# from typing import List, Dict, Any, Optional, Tuple, Iterator

# from langchain_openai import ChatOpenAI
# from langchain_core.prompts import ChatPromptTemplate

# from app.core.config import GRAPHS_DIR, OPENAI_API_KEY

# from app.api.schemas import Node, Edge, Graph

# # ── Parameters ───────────────────────────────────────────────────────────────
# LLM_MODEL_NAME: str = "gpt-4o-mini"
# LLM_TEMPERATURE: float = 0.1
# MIN_SCORE: float = 0.3
# BFS_DEPTH: int = 2
# BFS_MAX_NODES: int = 30
# TOP_K_CONTEXT: int = 40

# SYSTEM_PROMPT: str = """Siz "Bilim Bog'i" kutubxonasining AI kutubxonachisisiz.

# ## Kontekst formati:
# - [Ob'ekt] — kitob, muallif, janr kabi entitiylar
# - [Munosabat] — ularning bog'liqliklari

# ## Qoidalar:
# 1. FAQAT berilgan kontekstdagi ma'lumotlarga suyaning.
# 2. Kontekstda javob yo'q bo'lsa: "Hozircha bu haqida ma'lumotim yo'q" deyin.
# 3. O'zingizdan taxmin qilmang.
# 4. Javobni o'zbek tilida, samimiy va ixcham bering.
# 5. Agar kitob bo'lsa, uni o'qishga undovchi 1 ta jumlani qo'shing.

# ## Kontekst:
# {context}"""


# # # ── Data classes ─────────────────────────────────────────────────────────────

# # @dataclass
# # class Node:
# #     id: str
# #     type: str
# #     description: Optional[str] = None


# # @dataclass
# # class Edge:
# #     source: str
# #     target: str
# #     type: str
# #     description: Optional[str] = None


# # @dataclass
# # class Graph:
# #     nodes: List[Node] = field(default_factory=list)
# #     edges: List[Edge] = field(default_factory=list)


# # ── Scoring helpers ───────────────────────────────────────────────────────────

# def _normalize(text: str) -> str:
#     return re.sub(r"\s+", " ", text.lower().strip())


# def _token_overlap_score(query_tokens: List[str], text: str) -> float:
#     if not text or not query_tokens:
#         return 0.0
#     norm = _normalize(text)
#     score = 0.0
#     for token in query_tokens:
#         if token in norm:
#             score += 1.0
#         elif len(token) >= 4 and token[:int(len(token) * 0.6)] in norm:
#             score += 0.5
#     return score / len(query_tokens)


# def _score_node(node: Node, query_tokens: List[str]) -> float:
#     id_score = _token_overlap_score(query_tokens, node.id) * 1.5
#     desc_score = _token_overlap_score(query_tokens, node.description or "")
#     return id_score + desc_score


# def _score_edge(edge: Edge, query_tokens: List[str]) -> float:
#     src = _token_overlap_score(query_tokens, edge.source)
#     tgt = _token_overlap_score(query_tokens, edge.target)
#     typ = _token_overlap_score(query_tokens, edge.type)
#     dsc = _token_overlap_score(query_tokens, edge.description or "") * 0.5
#     return max(src, tgt) + typ + dsc


# # ── BFS expansion ─────────────────────────────────────────────────────────────

# def _bfs_expand(
#     seed_node_ids: set,
#     graph: Graph,
#     depth: int = 2,
#     max_nodes: int = 30,
# ) -> Tuple[set, set]:
#     adjacency: Dict[str, List[Tuple[str, Edge]]] = defaultdict(list)
#     for edge in graph.edges:
#         adjacency[edge.source].append((edge.target, edge))
#         adjacency[edge.target].append((edge.source, edge))

#     visited_nodes = set(seed_node_ids)
#     visited_edges: set = set()
#     queue = deque([(nid, 0) for nid in seed_node_ids])

#     while queue and len(visited_nodes) < max_nodes:
#         current_id, current_depth = queue.popleft()
#         if current_depth >= depth:
#             continue
#         for neighbor_id, edge in adjacency[current_id]:
#             edge_key = (edge.source, edge.target, edge.type)
#             if edge_key not in visited_edges:
#                 visited_edges.add(edge_key)
#             if neighbor_id not in visited_nodes and len(visited_nodes) < max_nodes:
#                 visited_nodes.add(neighbor_id)
#                 queue.append((neighbor_id, current_depth + 1))

#     return visited_nodes, visited_edges


# # ── Context builder ───────────────────────────────────────────────────────────

# def _build_context(
#     nodes_by_id: Dict[str, Node],
#     edge_set: set,
#     graph: Graph,
#     top_k: int = 40,
# ) -> str:
#     lines: List[str] = []

#     node_lines = [
#         f"[Ob'ekt] {nid} | turi: {node.type} | tavsif: {node.description or '—'}"
#         for nid, node in nodes_by_id.items()
#     ]
#     lines.extend(node_lines[: top_k // 2])

#     for src, tgt, typ in list(edge_set)[: top_k // 2]:
#         edge_obj = next(
#             (e for e in graph.edges if e.source == src and e.target == tgt and e.type == typ),
#             None,
#         )
#         desc = edge_obj.description if edge_obj and edge_obj.description else "—"
#         lines.append(f"[Munosabat] {src} --[{typ}]--> {tgt} | izoh: {desc}")

#     if not lines:
#         return "Berilgan savolga mos keladigan ma'lumot grafda topilmadi."

#     return "\n".join(lines)


# # ── Core pipeline ─────────────────────────────────────────────────────────────

# # graph_rag.py — _load_graphs() funksiyasiga qo'shing

# import __main__
# from app.api.schemas import Node, Edge, Graph

# def _load_graphs() -> List[Graph]:
#     # Pickle __main__ dan qidiradi — shu yerga inject qilamiz
#     __main__.Node = Node
#     __main__.Edge = Edge
#     __main__.Graph = Graph

#     graphs_path = os.path.join(GRAPHS_DIR, "extracted_graphs.pkl")
#     if not os.path.exists(graphs_path):
#         raise FileNotFoundError(f"Graph file not found: {graphs_path}")
#     with open(graphs_path, "rb") as f:
#         return pickle.load(f)


# def _extract_query_tokens(query: str, llm) -> List[str]:
#     entity_prompt = ChatPromptTemplate.from_messages([
#         ("system",
#          "Foydalanuvchi savolidan asosiy shaxslar, kitoblar, joylar va kalit so'zlarni ajrating. "
#          "Har bir so'z uchun 1-2 ta sinonim yoki qisqartma ham qo'shing. "
#          "FAQAT vergul bilan ajratilgan ro'yxat qaytaring, boshqa hech narsa yozmang."),
#         ("human", "{question}"),
#     ])
#     raw = (entity_prompt | llm).invoke({"question": query}).content
#     entities = [e.strip() for e in raw.split(",") if e.strip()]
#     return list({
#         tok
#         for ent in entities
#         for tok in re.sub(r"\s+", " ", ent.lower().strip()).split()
#         if len(tok) >= 3
#     })


# def _search_and_expand(
#     query_tokens: List[str],
#     all_graphs: List[Graph],
#     verbose: bool,
# ) -> Tuple[Dict[str, Node], set]:
#     scored_nodes: Dict[str, Tuple[float, Node, Graph]] = {}
#     scored_edges: List[Tuple[float, "Edge", Graph]] = []

#     for graph in all_graphs:
#         if graph is None:
#             continue
#         for node in graph.nodes:
#             sc = _score_node(node, query_tokens)
#             if sc >= MIN_SCORE:
#                 if node.id not in scored_nodes or sc > scored_nodes[node.id][0]:
#                     scored_nodes[node.id] = (sc, node, graph)
#         for edge in graph.edges:
#             sc = _score_edge(edge, query_tokens)
#             if sc >= MIN_SCORE:
#                 scored_edges.append((sc, edge, graph))

#     if verbose:
#         print(f"[3] Scored nodes: {len(scored_nodes)}, edges: {len(scored_edges)}")

#     # BFS expansion
#     graph_seeds: Dict[int, set] = defaultdict(set)
#     for node_id, (_, node, graph) in scored_nodes.items():
#         graph_seeds[id(graph)].add(node_id)
#     for _, edge, graph in scored_edges:
#         graph_seeds[id(graph)].add(edge.source)
#         graph_seeds[id(graph)].add(edge.target)

#     graph_by_id = {id(g): g for g in all_graphs if g}
#     all_visited_node_ids: set = set()
#     all_visited_edge_keys: set = set()

#     for gid, seeds in graph_seeds.items():
#         graph = graph_by_id.get(gid)
#         if not graph:
#             continue
#         visited_nodes, visited_edges = _bfs_expand(seeds, graph, BFS_DEPTH, BFS_MAX_NODES)
#         all_visited_node_ids |= visited_nodes
#         all_visited_edge_keys |= visited_edges

#     if verbose:
#         print(f"[4] After BFS: {len(all_visited_node_ids)} nodes, {len(all_visited_edge_keys)} edges")

#     # Collect final nodes
#     final_nodes: Dict[str, Node] = {nid: node for nid, (_, node, _) in scored_nodes.items()}
#     for nid in all_visited_node_ids:
#         if nid not in final_nodes:
#             for graph in all_graphs:
#                 if not graph:
#                     continue
#                 n = next((nd for nd in graph.nodes if nd.id == nid), None)
#                 if n:
#                     final_nodes[nid] = n
#                     break

#     final_edge_keys: set = all_visited_edge_keys.copy()
#     for _, edge, _ in scored_edges:
#         final_edge_keys.add((edge.source, edge.target, edge.type))

#     # Sort nodes by score, limit to TOP_K_CONTEXT
#     sorted_nodes: Dict[str, Node] = dict(
#         sorted(
#             final_nodes.items(),
#             key=lambda item: scored_nodes.get(item[0], (0,))[0],
#             reverse=True,
#         )[: TOP_K_CONTEXT // 2]
#     )

#     return sorted_nodes, final_edge_keys


# def run_graph_rag(query: str, verbose: bool = False) -> str:
#     """Run Graph RAG and return the full answer string."""
#     llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE, api_key = OPENAI_API_KEY)
#     all_graphs = _load_graphs()

#     if verbose:
#         print(f"[1] Loaded {len(all_graphs)} graphs.")
#         print(f"[Query] {query}")

#     query_tokens = _extract_query_tokens(query, llm)
#     if verbose:
#         print(f"[2] Tokens: {query_tokens}")

#     sorted_nodes, final_edge_keys = _search_and_expand(query_tokens, all_graphs, verbose)

#     all_graphs_flat = [g for g in all_graphs if g]
#     context_str = _build_context(
#         nodes_by_id=sorted_nodes,
#         edge_set=final_edge_keys,
#         graph=all_graphs_flat[0] if all_graphs_flat else Graph(),
#         top_k=TOP_K_CONTEXT,
#     )

#     if verbose:
#         print(f"[5] Context ({len(context_str)} chars):\n{context_str[:800]}")

#     final_prompt = ChatPromptTemplate.from_messages([
#         ("system", SYSTEM_PROMPT),
#         ("human", "Savol: {question}"),
#     ])

#     return llm.invoke(
#         final_prompt.format_messages(context=context_str, question=query)
#     ).content


# def stream_graph_rag(query: str) -> Iterator[str]:
#     """Run Graph RAG and yield answer tokens for streaming."""
#     llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
#     llm_streaming = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE, streaming=True)
#     all_graphs = _load_graphs()

#     query_tokens = _extract_query_tokens(query, llm)
#     sorted_nodes, final_edge_keys = _search_and_expand(query_tokens, all_graphs, verbose=False)

#     all_graphs_flat = [g for g in all_graphs if g]
#     context_str = _build_context(
#         nodes_by_id=sorted_nodes,
#         edge_set=final_edge_keys,
#         graph=all_graphs_flat[0] if all_graphs_flat else Graph(),
#         top_k=TOP_K_CONTEXT,
#     )

#     final_prompt = ChatPromptTemplate.from_messages([
#         ("system", SYSTEM_PROMPT),
#         ("human", "Savol: {question}"),
#     ])

#     for chunk in llm_streaming.stream(
#         final_prompt.format_messages(context=context_str, question=query)
#     ):
#         if chunk.content:
#             yield chunk.content


"""
Graph RAG:
- entity extraction
- scored graph search
- BFS expansion
- context building
- answer generation
- streaming support

Works with graphs.pkl saved from Colab / notebook __main__ classes.
"""

from __future__ import annotations

import os
import re
import pickle
import __main__
from functools import lru_cache
from collections import defaultdict, deque
from typing import List, Dict, Optional, Tuple, Iterator, Set

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import GRAPHS_DIR, OPENAI_API_KEY
from app.api.schemas import Node, Edge, Graph


# ─────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────
LLM_MODEL_NAME: str = "gpt-5.4-nano"
LLM_TEMPERATURE: float = 0.1

MIN_SCORE: float = 0.3
BFS_DEPTH: int = 2
BFS_MAX_NODES: int = 30
TOP_K_CONTEXT: int = 40

SYSTEM_PROMPT: str = """Siz "Bilim Bog'i" kutubxonasining AI kutubxonachisisiz.

## Kontekst formati:
- [Ob'ekt] — kitob, muallif, janr kabi entitiylar
- [Munosabat] — ularning bog'liqliklari

## Qoidalar:
1. FAQAT berilgan kontekstdagi ma'lumotlarga suyaning.
2. Kontekstda javob yo'q bo'lsa: "Hozircha bu haqida ma'lumotim yo'q" deyin.
3. O'zingizdan taxmin qilmang.
4. Javobni o'zbek tilida, samimiy va ixcham bering.
5. Agar kitob bo'lsa, uni o'qishga undovchi 1 ta jumlani qo'shing.

## Kontekst:
{context}"""


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def _tokenize_fallback(query: str) -> List[str]:
    """
    If LLM entity extraction fails, use a simple fallback tokenizer.
    """
    tokens = re.findall(r"[a-zA-Z0-9а-яА-Яʻʻ’']+", query.lower())
    return [t for t in tokens if len(t) >= 3]


def _token_overlap_score(query_tokens: List[str], text: str) -> float:
    if not text or not query_tokens:
        return 0.0

    norm = _normalize(text)
    score = 0.0

    for token in query_tokens:
        if token in norm:
            score += 1.0
        else:
            if len(token) >= 4 and token[: int(len(token) * 0.6)] in norm:
                score += 0.5

    return score / len(query_tokens)


def _score_node(node: Node, query_tokens: List[str]) -> float:
    id_score = _token_overlap_score(query_tokens, node.id) * 1.5
    desc_score = _token_overlap_score(query_tokens, node.description or "")
    return id_score + desc_score


def _score_edge(edge: Edge, query_tokens: List[str]) -> float:
    src = _token_overlap_score(query_tokens, edge.source)
    tgt = _token_overlap_score(query_tokens, edge.target)
    typ = _token_overlap_score(query_tokens, edge.type)
    dsc = _token_overlap_score(query_tokens, edge.description or "") * 0.5
    return max(src, tgt) + typ + dsc


def _bfs_expand(
    seed_node_ids: Set[str],
    graph: Graph,
    depth: int = 2,
    max_nodes: int = 30,
) -> Tuple[Set[str], Set[Tuple[str, str, str]]]:
    """
    BFS expansion from seed nodes.
    Returns: (visited_node_ids, visited_edge_keys)
    """
    adjacency: Dict[str, List[Tuple[str, Edge]]] = defaultdict(list)

    for edge in graph.edges:
        adjacency[edge.source].append((edge.target, edge))
        adjacency[edge.target].append((edge.source, edge))  # undirected traversal

    visited_nodes: Set[str] = set(seed_node_ids)
    visited_edges: Set[Tuple[str, str, str]] = set()
    queue = deque([(nid, 0) for nid in seed_node_ids])

    while queue and len(visited_nodes) < max_nodes:
        current_id, current_depth = queue.popleft()

        if current_depth >= depth:
            continue

        for neighbor_id, edge in adjacency.get(current_id, []):
            edge_key = (edge.source, edge.target, edge.type)
            visited_edges.add(edge_key)

            if neighbor_id not in visited_nodes and len(visited_nodes) < max_nodes:
                visited_nodes.add(neighbor_id)
                queue.append((neighbor_id, current_depth + 1))

    return visited_nodes, visited_edges


def _build_context(
    nodes_by_id: Dict[str, Node],
    edge_set: Set[Tuple[str, str, str]],
    all_graphs: List[Graph],
    top_k: int = 40,
) -> str:
    """
    Build compact LLM context from nodes and edges.
    """
    lines: List[str] = []

    # Node lines
    sorted_nodes = list(nodes_by_id.items())
    node_lines = [
        f"[Ob'ekt] {nid} | turi: {node.type} | tavsif: {node.description or '—'}"
        for nid, node in sorted_nodes
    ]
    lines.extend(node_lines[: top_k // 2])

    # Edge lookup from any graph
    for src, tgt, typ in list(edge_set)[: top_k // 2]:
        edge_obj = None
        for graph in all_graphs:
            edge_obj = next(
                (
                    e
                    for e in graph.edges
                    if e.source == src and e.target == tgt and e.type == typ
                ),
                None,
            )
            if edge_obj:
                break

        desc = edge_obj.description if edge_obj and edge_obj.description else "—"
        lines.append(f"[Munosabat] {src} --[{typ}]--> {tgt} | izoh: {desc}")

    if not lines:
        return "Berilgan savolga mos keladigan ma'lumot grafda topilmadi."

    return "\n".join(lines)


# ─────────────────────────────────────────────
# Graph loading
# ─────────────────────────────────────────────
@lru_cache(maxsize=1)
def _load_graphs() -> List[Graph]:
    """
    Load graphs from pickle.

    Important:
    If the pickle was created in Colab / notebook, classes may be stored under
    __main__.Node / __main__.Edge / __main__.Graph.
    We inject our classes into __main__ before loading.
    """
    __main__.Node = Node
    __main__.Edge = Edge
    __main__.Graph = Graph

    graphs_path = os.path.join(GRAPHS_DIR, "extracted_graphs.pkl")
    if not os.path.exists(graphs_path):
        raise FileNotFoundError(f"Graph file not found: {graphs_path}")

    with open(graphs_path, "rb") as f:
        graphs = pickle.load(f)

    if not isinstance(graphs, list):
        raise ValueError("Pickle file must contain a list of Graph objects.")

    return graphs


# ─────────────────────────────────────────────
# Query token extraction
# ─────────────────────────────────────────────
def _extract_query_tokens(query: str, llm: ChatOpenAI) -> List[str]:
    """
    Use LLM to extract query entities / keywords.
    Fallback to simple tokenizer if LLM fails.
    """
    entity_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Foydalanuvchi savolidan asosiy shaxslar, kitoblar, joylar va kalit so'zlarni ajrating. "
                "Har bir so'z uchun 1-2 ta sinonim yoki qisqartma ham qo'shing. "
                "FAQAT vergul bilan ajratilgan ro'yxat qaytaring, boshqa hech narsa yozmang.",
            ),
            ("human", "{question}"),
        ]
    )

    try:
        raw = (entity_prompt | llm).invoke({"question": query}).content
        entities = [e.strip() for e in raw.split(",") if e.strip()]

        tokens = {
            tok
            for ent in entities
            for tok in _normalize(ent).split()
            if len(tok) >= 3
        }

        if tokens:
            return list(tokens)

    except Exception:
        pass

    return _tokenize_fallback(query)


# ─────────────────────────────────────────────
# Search + expand
# ─────────────────────────────────────────────
def _search_and_expand(
    query_tokens: List[str],
    all_graphs: List[Graph],
    verbose: bool = False,
) -> Tuple[Dict[str, Node], Set[Tuple[str, str, str]]]:
    scored_nodes: Dict[str, Tuple[float, Node, Graph]] = {}
    scored_edges: List[Tuple[float, Edge, Graph]] = []

    for graph in all_graphs:
        if graph is None:
            continue

        for node in graph.nodes:
            sc = _score_node(node, query_tokens)
            if sc >= MIN_SCORE:
                if node.id not in scored_nodes or sc > scored_nodes[node.id][0]:
                    scored_nodes[node.id] = (sc, node, graph)

        for edge in graph.edges:
            sc = _score_edge(edge, query_tokens)
            if sc >= MIN_SCORE:
                scored_edges.append((sc, edge, graph))

    if verbose:
        print(f"[3] Scored nodes: {len(scored_nodes)}, edges: {len(scored_edges)}")

    # Seed nodes per graph
    graph_seeds: Dict[int, Set[str]] = defaultdict(set)

    for node_id, (_, node, graph) in scored_nodes.items():
        graph_seeds[id(graph)].add(node_id)

    for _, edge, graph in scored_edges:
        graph_seeds[id(graph)].add(edge.source)
        graph_seeds[id(graph)].add(edge.target)

    graph_by_id: Dict[int, Graph] = {id(g): g for g in all_graphs if g}
    all_visited_node_ids: Set[str] = set()
    all_visited_edge_keys: Set[Tuple[str, str, str]] = set()

    for gid, seeds in graph_seeds.items():
        graph = graph_by_id.get(gid)
        if not graph:
            continue

        visited_nodes, visited_edges = _bfs_expand(
            seed_node_ids=seeds,
            graph=graph,
            depth=BFS_DEPTH,
            max_nodes=BFS_MAX_NODES,
        )
        all_visited_node_ids |= visited_nodes
        all_visited_edge_keys |= visited_edges

    if verbose:
        print(f"[4] After BFS: {len(all_visited_node_ids)} nodes, {len(all_visited_edge_keys)} edges")

    # Final nodes
    final_nodes: Dict[str, Node] = {nid: node for nid, (_, node, _) in scored_nodes.items()}

    for nid in all_visited_node_ids:
        if nid not in final_nodes:
            for graph in all_graphs:
                if not graph:
                    continue
                n = next((nd for nd in graph.nodes if nd.id == nid), None)
                if n:
                    final_nodes[nid] = n
                    break

    # Final edges
    final_edge_keys: Set[Tuple[str, str, str]] = set(all_visited_edge_keys)
    for _, edge, _ in scored_edges:
        final_edge_keys.add((edge.source, edge.target, edge.type))

    # Sort nodes by score
    sorted_nodes = dict(
        sorted(
            final_nodes.items(),
            key=lambda item: scored_nodes.get(item[0], (0.0,))[0],
            reverse=True,
        )[: TOP_K_CONTEXT // 2]
    )

    return sorted_nodes, final_edge_keys


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
def run_graph_rag(query: str, verbose: bool = False) -> str:
    """
    Run Graph RAG and return final answer as string.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set.")

    llm = ChatOpenAI(
        model=LLM_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
        api_key=OPENAI_API_KEY,
    )

    all_graphs = _load_graphs()

    if verbose:
        print(f"[1] Loaded {len(all_graphs)} graphs.")
        print(f"[Query] {query}")

    query_tokens = _extract_query_tokens(query, llm)

    if verbose:
        print(f"[2] Tokens: {query_tokens}")

    sorted_nodes, final_edge_keys = _search_and_expand(
        query_tokens=query_tokens,
        all_graphs=all_graphs,
        verbose=verbose,
    )

    context_str = _build_context(
        nodes_by_id=sorted_nodes,
        edge_set=final_edge_keys,
        all_graphs=all_graphs,
        top_k=TOP_K_CONTEXT,
    )

    if verbose:
        print(f"[5] Context ({len(context_str)} chars):")
        print(context_str[:800])

    final_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Savol: {question}"),
        ]
    )

    response = llm.invoke(
        final_prompt.format_messages(context=context_str, question=query)
    ).content

    if verbose:
        print(f"[6] Answer:\n{response}")

    return response


def stream_graph_rag(query: str) -> Iterator[str]:
    """
    Streaming version of Graph RAG.
    Yields answer chunks as strings.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set.")

    llm_for_extract = ChatOpenAI(
        model=LLM_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
        api_key=OPENAI_API_KEY,
    )

    llm_stream = ChatOpenAI(
        model=LLM_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
        api_key=OPENAI_API_KEY,
        streaming=True,
    )

    all_graphs = _load_graphs()
    query_tokens = _extract_query_tokens(query, llm_for_extract)

    sorted_nodes, final_edge_keys = _search_and_expand(
        query_tokens=query_tokens,
        all_graphs=all_graphs,
        verbose=False,
    )

    context_str = _build_context(
        nodes_by_id=sorted_nodes,
        edge_set=final_edge_keys,
        all_graphs=all_graphs,
        top_k=TOP_K_CONTEXT,
    )

    final_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Savol: {question}"),
        ]
    )

    messages = final_prompt.format_messages(context=context_str, question=query)

    for chunk in llm_stream.stream(messages):
        if chunk.content:
            yield chunk.content