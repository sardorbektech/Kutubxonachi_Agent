"""
Advanced RAG — multi-query expansion, hybrid search (FAISS + BM25),
MMR deduplication, CrossEncoder reranking, and context quality gating.
"""

import os
import math
from typing import List, Tuple, Iterator

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

from app.core.config import VECTORS_DIR, EMBED_MODEL_NAME, RERANKER_MODEL_NAME, OPENAI_API_KEY

# ── Parameters ───────────────────────────────────────────────────────────────
LLM_MODEL_NAME: str = "gpt-4o-mini"
LLM_TEMPERATURE: float = 0.1
INITIAL_K_DENSE: int = 15
INITIAL_K_SPARSE: int = 15
MMR_POOL: int = 30
MMR_TOP_N: int = 12
RERANK_TOP_N: int = 5
MIN_RERANK_SCORE: float = -5.0

SYSTEM_PROMPT: str = """Siz "Bilim Bog'i" kutubxonasining AI kutubxonachisisiz.

## Qoidalar:
1. FAQAT berilgan kontekstdagi ma'lumotga asoslaning.
2. Kontekstda javob yo'q bo'lsa: "Bu haqida aniq ma'lumotim yo'q" deying.
3. Imkon qadar manba (kitob nomi / sahifa) keltiring.
4. Javobni o'zbek tilida, samimiy va ixcham yozing.
5. Agar kitob haqida so'ralsa, uni o'qishga undovchi 1 jumla qo'shing.

## Kontekst:
{context}"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rrf_fusion(
    ranked_lists: List[List[Document]],
    k: int = 60,
) -> List[Tuple[float, Document]]:
    """Reciprocal Rank Fusion across multiple ranked document lists."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = doc.page_content[:120]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            doc_map[key] = doc

    return sorted(
        [(sc, doc_map[key]) for key, sc in scores.items()],
        key=lambda x: x[0],
        reverse=True,
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _mmr_select(
    docs: List[Document],
    embeddings_model,
    query: str,
    top_n: int,
    lambda_mult: float = 0.6,
) -> List[Document]:
    """Maximal Marginal Relevance — balances relevance and diversity."""
    if len(docs) <= top_n:
        return docs

    texts = [doc.page_content for doc in docs]
    all_embs = np.array(embeddings_model.embed_documents(texts))
    q_emb = np.array(embeddings_model.embed_query(query))
    rel_scores = [_cosine(q_emb, emb) for emb in all_embs]

    selected_idx: List[int] = []
    remaining_idx = list(range(len(docs)))

    for _ in range(top_n):
        if not remaining_idx:
            break
        if not selected_idx:
            best = max(remaining_idx, key=lambda i: rel_scores[i])
        else:
            def mmr_score(i: int) -> float:
                rel = lambda_mult * rel_scores[i]
                sim = max(_cosine(all_embs[i], all_embs[j]) for j in selected_idx)
                return rel - (1 - lambda_mult) * sim

            best = max(remaining_idx, key=mmr_score)

        selected_idx.append(best)
        remaining_idx.remove(best)

    return [docs[i] for i in selected_idx]


def _build_context(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[Manba: {doc.metadata.get('source', '?')}, "
        f"sahifa {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in docs
    )


def _expand_queries(query: str, llm) -> List[str]:
    """Generate 3 query variants via LLM for multi-query expansion."""
    expand_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Siz kutubxona qidiruv tizimi uchun savollarni kengaytirasiz. "
         "Berilgan savolning 3 xil so'z birikmasi variantini yarating. "
         "Har bir variant alohida qatorda bo'lsin — boshqa hech narsa yozmang."),
        ("human", "{question}"),
    ])
    raw = (expand_prompt | llm).invoke({"question": query}).content
    variants = [
        line.strip().lstrip("0123456789.-) ")
        for line in raw.strip().splitlines()
        if line.strip()
    ][:3]
    return [query] + variants


def _retrieve_and_rerank(
    query: str,
    vectorstore: FAISS,
    bm25_retriever: BM25Retriever,
    embeddings,
    llm,
    verbose: bool,
) -> Tuple[List[Document], float]:
    """Full retrieval pipeline; returns (final_docs, best_rerank_score)."""

    # 1. Multi-query expansion
    query_variants = _expand_queries(query, llm)
    if verbose:
        print(f"[1] Query variants: {query_variants}")

    # 2. Hybrid retrieval + RRF fusion
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": INITIAL_K_DENSE})
    all_ranked: List[List[Document]] = []

    for variant in query_variants:
        all_ranked.append(dense_retriever.invoke(variant))
        all_ranked.append(bm25_retriever.invoke(variant))

    fused = _rrf_fusion(all_ranked)
    pool_docs = [doc for _, doc in fused[:MMR_POOL]]
    if verbose:
        print(f"[2] After RRF fusion: {len(pool_docs)} docs in pool")

    # 3. MMR deduplication
    mmr_docs = _mmr_select(pool_docs, embeddings, query, MMR_TOP_N, lambda_mult=0.65)
    if verbose:
        print(f"[3] After MMR: {len(mmr_docs)} docs")

    # 4. CrossEncoder reranking
    reranker = CrossEncoder(RERANKER_MODEL_NAME)
    pairs = [(query, doc.page_content) for doc in mmr_docs]
    scores = reranker.predict(pairs)
    scored = sorted(zip(scores, mmr_docs), key=lambda x: x[0], reverse=True)
    reranked = scored[:RERANK_TOP_N]

    if verbose:
        for i, (sc, doc) in enumerate(reranked):
            print(f"  #{i+1} score={sc:.3f} | {doc.page_content[:80]}...")

    best_score = reranked[0][0] if reranked else -999.0
    final_docs = [doc for _, doc in reranked]
    return final_docs, best_score


def run_advanced_rag(query: str, verbose: bool = False) -> str:
    """Run Advanced RAG and return the full answer string."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE, api_key = OPENAI_API_KEY)

    faiss_index_path = os.path.join(VECTORS_DIR, "vectors")
    if not os.path.exists(faiss_index_path):
        raise FileNotFoundError(f"FAISS index not found: {faiss_index_path}")

    vectorstore = FAISS.load_local(
        faiss_index_path, embeddings, allow_dangerous_deserialization=True
    )
    all_docs: List[Document] = list(vectorstore.docstore._dict.values())
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = INITIAL_K_SPARSE

    final_docs, best_score = _retrieve_and_rerank(
        query, vectorstore, bm25_retriever, embeddings, llm, verbose
    )

    if best_score < MIN_RERANK_SCORE:
        return (
            "Kechirasiz, savolingizga kutubxona ma'lumotlar bazasidan mos "
            "ma'lumot topa olmadim. Boshqacha so'z bilan so'rash yoki "
            "boshqa mavzuni sinab ko'rishingiz mumkin."
        )

    context_text = _build_context(final_docs)
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Savol: {question}"),
    ])

    return llm.invoke(
        answer_prompt.format_messages(context=context_text, question=query)
    ).content


def stream_advanced_rag(query: str) -> Iterator[str]:
    """Run Advanced RAG and yield answer tokens for streaming."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
    llm_streaming = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE, streaming=True)

    faiss_index_path = os.path.join(VECTORS_DIR, "vectors")
    if not os.path.exists(faiss_index_path):
        raise FileNotFoundError(f"FAISS index not found: {faiss_index_path}")

    vectorstore = FAISS.load_local(
        faiss_index_path, embeddings, allow_dangerous_deserialization=True
    )
    all_docs: List[Document] = list(vectorstore.docstore._dict.values())
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = INITIAL_K_SPARSE

    final_docs, best_score = _retrieve_and_rerank(
        query, vectorstore, bm25_retriever, embeddings, llm, verbose=False
    )

    if best_score < MIN_RERANK_SCORE:
        yield (
            "Kechirasiz, savolingizga kutubxona ma'lumotlar bazasidan mos "
            "ma'lumot topa olmadim."
        )
        return

    context_text = _build_context(final_docs)
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Savol: {question}"),
    ])

    for chunk in llm_streaming.stream(
        answer_prompt.format_messages(context=context_text, question=query)
    ):
        if chunk.content:
            yield chunk.content
