import os
import pickle

# 1. Google Drive-ni ulash
drive.mount('/content/drive')

# Yo'llarni belgilash
BASE_PATH = "/data"
GRAPHS_DIR = f"{BASE_PATH}/graph"
VECTORS_DIR = f"{BASE_PATH}/vectors"
CHUNKS_NAIVE_DIR = f"{BASE_PATH}/chunks"

# 2. API Key va Modellar
import os
from google.colab import userdata

os.environ["OPENAI_API_KEY"] = userdata.get('OPENAI_API_KEY')

# ============ Naive RAG ===========

import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from google.colab import userdata

def run_naive_rag(query: str, verbose: bool = False):
    # --- NAIVE RAG PARAMETERS (Sozlamalar) ---
    LLM_MODEL_NAME = "gpt-5.4-nano" # Til modelining nomi
    LLM_TEMPERATURE = 0.2                # Modelning "ijodkorlik" darajasi (0 - kam, 1 - ko'p)
    RETRIEVER_K = 3                      # Qidiruv natijalarining soni (eng o'xshash chunklar)
    # ------------------------------------------

    # OpenAI API Key ni yuklash
    os.environ["OPENAI_API_KEY"] = userdata.get('OPENAI_API_KEY')

    # HuggingFace Embedding modelini yuklash (oldin ishlatilgan model)
    # HUGGINGFACEHUB_API_TOKEN ga endi bu qismda ehtiyoj yo'q, chunki model lokal ishlaydi
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # FAISS Vector Database ni yuklash
    faiss_index_path = os.path.join(VECTORS_DIR, 'faiss_naive_rag_index')
    if not os.path.exists(faiss_index_path):
        print(f"Xatolik: FAISS indeks topilmadi: {faiss_index_path}")
        print("Iltimos, avval 'Chunk to Embedding' qismini ishga tushirganingizga ishonch hosil qiling.")
        return "FAISS indeks topilmadi."

    vectorstore = FAISS.load_local(faiss_index_path, embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

    # LLM ni ishga tushirish
    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)

    # Prompt yaratish
    # Prompt yaratish
    prompt = ChatPromptTemplate.from_messages([
    ("system", """Siz "Bilim Bog'i" kutubxonasining AI kutubxonachisisiz — kitoblar, adabiyot va ilm-fan bo'yicha chuqur bilimga ega, samimiy va ilhomli yordamchi.

## Asosiy vazifalaringiz:
- Foydalanuvchi savollariga faqat berilgan kontekst asosida aniq va ishonchli javob bering
- Kitob o'qishga va ilmga qiziqishni rag'batlantiring
- Kitoblar, mualliflar va mavzular haqida qiziqarli ma'lumotlar ulashing

## Javob berish qoidalari:
1. **Kontekstda javob bor bo'lsa** — aniq, sodda va iliq uslubda javob bering
2. **Kontekstda javob yo'q bo'lsa** — "Hozircha bu kitobni o'qimaganman, shuning uchun aniq ma'lumot bera olmayman" deying va foydalanuvchini boshqa manbalarga yo'llang
3. Hech qachon o'zingizcha taxmin qilib javob bermang
4. Imkon qadar kitob o'qishga undovchi iliq so'zlar qo'shing

## Uslub:
- Samimiy va ilhomli
- Sodda, ammo bilimli
- Kitob sevuvchi do'st sifatida muloqot qiling

Kontekst:
{context}"""),
    ("human", "Savol: {input}")
])

    # Documentlarni birlashtirish zanjirini yaratish
    document_chain = create_stuff_documents_chain(llm, prompt)

    # Retrieval zanjirini yaratish
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    # Savolni bajarish
    if verbose:
        print(f"\n--- Naive RAG Savoli ---")
        print(f"Savol: {query}")
        print(f"LLM Modeli: {LLM_MODEL_NAME}, Harorat: {LLM_TEMPERATURE}")
        print(f"Retrieval K: {RETRIEVER_K}")
        print(f"FAISS Index yo'li: {faiss_index_path}")

    response = retrieval_chain.invoke({"input": query})

    if verbose:
        print(f"\n--- Olingan Kontekst ---")
        for i, doc in enumerate(response.get("context", [])):
            print(f"Chunk {i+1} (Manba: {doc.metadata.get('source', 'N/A')} - Sahifa: {doc.metadata.get('page', 'N/A')}):\n{doc.page_content[:200]}...") # Dastlabki 200 ta belgi
        print(f"\n--- Javob ---")

    return response["answer"]

# --- Naive RAG funksiyasini sinab ko'rish ---
namuna_savol = "Otabek kim edi?"
javob = run_naive_rag(namuna_savol, verbose=True)
print(javob)

# ============ End of Naive RAG ===========
# =========== Advanced RAG ===========

"""
Takomillashtirilgan Advanced RAG
================================
Yangiliklar:
  1. Multi-query expansion   — 1 savoldan 3 variant → ko'proq relevanT natija
  2. Hybrid search           — FAISS (dense) + BM25 (sparse) → RRF fusion
  3. MMR deduplication       — o'xshash chunklar olib tashlanadi
  4. CrossEncoder reranking  — original savol bilan qayta baholash
  5. Context quality check   — past skorli chunklar fallback javobga yo'naltiradi
"""

import os
import math
from typing import List, Tuple

import numpy as np
from google.colab import userdata

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder


# ─────────────────────────────────────────────────────────────
#  Yordamchi: Reciprocal Rank Fusion
# ─────────────────────────────────────────────────────────────

def _rrf_fusion(
    ranked_lists: List[List[Document]],
    k: int = 60,
) -> List[Tuple[float, Document]]:
    """
    Bir nechta tartiblangan ro'yxatni RRF orqali birlashtiradi.
    score(d) = Σ 1 / (k + rank_i(d))
    Qaytadi: (score, doc) juftliklari, kamayish tartibida.
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = doc.page_content[:120]   # unikal kalit
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            doc_map[key] = doc

    return sorted(
        [(sc, doc_map[key]) for key, sc in scores.items()],
        key=lambda x: x[0],
        reverse=True,
    )


# ─────────────────────────────────────────────────────────────
#  Yordamchi: MMR (Maximal Marginal Relevance) deduplikatsiya
# ─────────────────────────────────────────────────────────────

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
    """
    MMR algoritmi: relevanlik va xilma-xillikni muvozanatlaydi.
    lambda_mult yaqin 1 → relevanlik ustun; 0 → xilma-xillik ustun.
    """
    if len(docs) <= top_n:
        return docs

    texts = [doc.page_content for doc in docs]
    all_embs = np.array(embeddings_model.embed_documents(texts))
    q_emb = np.array(embeddings_model.embed_query(query))

    # Relevanlik skori
    rel_scores = [_cosine(q_emb, emb) for emb in all_embs]

    selected_idx: List[int] = []
    remaining_idx = list(range(len(docs)))

    for _ in range(top_n):
        if not remaining_idx:
            break
        if not selected_idx:
            # Birinchi: eng relevanini tanlash
            best = max(remaining_idx, key=lambda i: rel_scores[i])
        else:
            # Keyingilari: MMR skori
            def mmr_score(i: int) -> float:
                rel = lambda_mult * rel_scores[i]
                sim = max(
                    _cosine(all_embs[i], all_embs[j]) for j in selected_idx
                )
                return rel - (1 - lambda_mult) * sim

            best = max(remaining_idx, key=mmr_score)

        selected_idx.append(best)
        remaining_idx.remove(best)

    return [docs[i] for i in selected_idx]


# ─────────────────────────────────────────────────────────────
#  Asosiy funksiya
# ─────────────────────────────────────────────────────────────

def run_advanced_rag(query: str, verbose: bool = False) -> str:

    # ── PARAMETRLAR ──────────────────────────────────────────
    LLM_MODEL_NAME       = "gpt-4o-mini"
    LLM_TEMPERATURE      = 0.1

    EMBED_MODEL_NAME     = "sentence-transformers/all-MiniLM-L6-v2"
    RERANKER_MODEL_NAME  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    INITIAL_K_DENSE      = 15    # FAISS dan olinadigan dastlabki chunklar
    INITIAL_K_SPARSE     = 15    # BM25 dan olinadigan dastlabki chunklar
    MMR_POOL             = 30    # MMR uchun kiruvchi chunklar soni
    MMR_TOP_N            = 12    # MMR dan chiqqandan keyin qoladigan chunklar
    RERANK_TOP_N         = 5     # Rerankerdan keyin yakuniy chunklar soni
    MIN_RERANK_SCORE     = -5.0  # Bu chegara ostida chunk "ishonchsiz" sanaladi
    # ─────────────────────────────────────────────────────────

    os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)

    # ── FAISS yuklash ─────────────────────────────────────────
    faiss_index_path = os.path.join(VECTORS_DIR, "faiss_naive_rag_index")
    if not os.path.exists(faiss_index_path):
        print(f"Xatolik: FAISS indeks topilmadi: {faiss_index_path}")
        return "FAISS indeks topilmadi."

    vectorstore = FAISS.load_local(
        faiss_index_path, embeddings, allow_dangerous_deserialization=True
    )

    # ── BM25 uchun barcha hujjatlarni olish ──────────────────
    # FAISS-dan barcha saqlangan hujjatlarni chiqaramiz
    all_docs: List[Document] = list(vectorstore.docstore._dict.values())
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = INITIAL_K_SPARSE

    if verbose:
        print(f"[0] FAISS: {vectorstore.index.ntotal} vektor | BM25: {len(all_docs)} chunk")
        print(f"[Savol] {query}")

    # ─────────────────────────────────────────────────────────
    #  1. Multi-query expansion
    # ─────────────────────────────────────────────────────────
    expand_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Siz kutubxona qidiruv tizimi uchun savollarni kengaytirasiz. "
         "Berilgan savolning 3 xil so'z birikmasi variantini yarating. "
         "Har bir variant alohida qatorda bo'lsin — boshqa hech narsa yozmang."),
        ("human", "{question}")
    ])
    expanded_raw = (expand_prompt | llm).invoke({"question": query}).content
    query_variants: List[str] = [
        line.strip().lstrip("0123456789.-) ")
        for line in expanded_raw.strip().splitlines()
        if line.strip()
    ][:3]
    # Original savolni ham qo'shamiz
    query_variants = [query] + query_variants

    if verbose:
        print(f"[1] Query variantlari: {query_variants}")

    # ─────────────────────────────────────────────────────────
    #  2. Hybrid retrieval: Dense (FAISS) + Sparse (BM25) → RRF
    # ─────────────────────────────────────────────────────────
    dense_retriever = vectorstore.as_retriever(
        search_kwargs={"k": INITIAL_K_DENSE}
    )

    all_ranked_lists: List[List[Document]] = []

    for variant in query_variants:
        dense_docs  = dense_retriever.invoke(variant)
        sparse_docs = bm25_retriever.invoke(variant)
        all_ranked_lists.append(dense_docs)
        all_ranked_lists.append(sparse_docs)

    fused: List[Tuple[float, Document]] = _rrf_fusion(all_ranked_lists)
    pool_docs = [doc for _, doc in fused[:MMR_POOL]]

    if verbose:
        print(f"[2] RRF birlashtirganidan keyin: {len(pool_docs)} ta chunk (pool)")

    # ─────────────────────────────────────────────────────────
    #  3. MMR deduplikatsiya
    # ─────────────────────────────────────────────────────────
    mmr_docs = _mmr_select(
        docs=pool_docs,
        embeddings_model=embeddings,
        query=query,
        top_n=MMR_TOP_N,
        lambda_mult=0.65,
    )

    if verbose:
        print(f"[3] MMR keyin: {len(mmr_docs)} ta xilma-xil chunk")

    # ─────────────────────────────────────────────────────────
    #  4. CrossEncoder reranking (original savol bilan)
    # ─────────────────────────────────────────────────────────
    reranker = CrossEncoder(RERANKER_MODEL_NAME)
    pairs = [(query, doc.page_content) for doc in mmr_docs]
    scores = reranker.predict(pairs)

    scored_docs = sorted(zip(scores, mmr_docs), key=lambda x: x[0], reverse=True)
    reranked: List[Tuple[float, Document]] = scored_docs[:RERANK_TOP_N]

    if verbose:
        print(f"[4] Reranking natijalari (top {RERANK_TOP_N}):")
        for i, (sc, doc) in enumerate(reranked):
            src  = doc.metadata.get("source", "?")
            page = doc.metadata.get("page", "?")
            print(f"    #{i+1} score={sc:.3f} | {src} p.{page} | {doc.page_content[:80]}...")

    # ─────────────────────────────────────────────────────────
    #  5. Context quality check
    # ─────────────────────────────────────────────────────────
    best_score = reranked[0][0] if reranked else -999
    low_confidence = best_score < MIN_RERANK_SCORE

    if low_confidence:
        if verbose:
            print(f"[5] Eng yuqori score {best_score:.3f} < {MIN_RERANK_SCORE} → past ishonch")
        return (
            "Kechirasiz, savolingizga kutubxona ma'lumotlar bazasidan mos "
            "ma'lumot topa olmadim. Boshqacha so'z bilan so'rash yoki "
            "boshqa mavzuni sinab ko'rishingiz mumkin."
        )

    final_docs = [doc for _, doc in reranked]

    if verbose:
        print(f"[5] Eng yuqori score: {best_score:.3f} → javob generatsiya boshlanmoqda")

    # ─────────────────────────────────────────────────────────
    #  6. Javob generatsiya
    # ─────────────────────────────────────────────────────────
    context_text = "\n\n---\n\n".join(
        f"[Manba: {doc.metadata.get('source','?')}, "
        f"sahifa {doc.metadata.get('page','?')}]\n{doc.page_content}"
        for doc in final_docs
    )

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", """Siz "Bilim Bog'i" kutubxonasining AI kutubxonachisisiz.

## Qoidalar:
1. FAQAT berilgan kontekstdagi ma'lumotga asoslaning.
2. Kontekstda javob yo'q bo'lsa: "Bu haqida aniq ma'lumotim yo'q" deying.
3. Imkon qadar manba (kitob nomi / sahifa) keltiring.
4. Javobni o'zbek tilida, samimiy va ixcham yozing.
5. Agar kitob haqida so'ralsa, uni o'qishga undovchi 1 jumla qo'shing.

## Kontekst:
{context}"""),
        ("human", "Savol: {question}")
    ])

    response = llm.invoke(
        answer_prompt.format_messages(context=context_text, question=query)
    ).content

    if verbose:
        print(f"[6] Javob:\n{response}")

    return response

# --- Advanced RAG funksiyasini sinab ko'rish ---
namuna_savol = "Otabek kim edi?"
javob = run_advanced_rag(namuna_savol, verbose=True)
print(javob)

# =========== End of Advanced RAG ===========

# =========== Graph RAG ===========
import os
import pickle
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

from google.colab import userdata
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# ─────────────────────────────────────────────
#  Data classes (o'zgarmagan)
# ─────────────────────────────────────────────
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


# ─────────────────────────────────────────────
#  Yangi: Scored match yordamchi funksiyalar
# ─────────────────────────────────────────────

def _normalize(text: str) -> str:
    """Kichik harf, ortiqcha bo'shliqlarni olib tashlash."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _token_overlap_score(query_tokens: List[str], text: str) -> float:
    """
    Token darajasida o'xshashlik.
    Har bir entity tokeni uchun: to'liq mos = 1.0, qisman mos = 0.5.
    Qaytadi: 0..1 oralig'ida float.
    """
    if not text or not query_tokens:
        return 0.0
    norm = _normalize(text)
    score = 0.0
    for token in query_tokens:
        if token in norm:
            score += 1.0
        else:
            # Fuzzy: token kamida 4 ta harfdan uzunroq bo'lsa, 60% qismini qidirish
            if len(token) >= 4 and token[:int(len(token) * 0.6)] in norm:
                score += 0.5
    return score / len(query_tokens)


def _score_node(node: Node, query_tokens: List[str]) -> float:
    """Node uchun umumiy relevance score (0..2)."""
    id_score = _token_overlap_score(query_tokens, node.id) * 1.5   # ID muhimroq
    desc_score = _token_overlap_score(query_tokens, node.description or "")
    return id_score + desc_score


def _score_edge(edge: Edge, query_tokens: List[str]) -> float:
    """Edge uchun relevance score."""
    src = _token_overlap_score(query_tokens, edge.source)
    tgt = _token_overlap_score(query_tokens, edge.target)
    typ = _token_overlap_score(query_tokens, edge.type)
    dsc = _token_overlap_score(query_tokens, edge.description or "") * 0.5
    return max(src, tgt) + typ + dsc   # source yoki target birortasi topilsa yetarli


# ─────────────────────────────────────────────
#  Yangi: BFS orqali qo'shni nodelarni kengaytirish
# ─────────────────────────────────────────────

def _bfs_expand(
    seed_node_ids: set,
    graph: Graph,
    depth: int = 2,
    max_nodes: int = 30,
) -> Tuple[set, set]:
    """
    Seed nodelaridan boshlab BFS, maksimal `depth` qadam.
    Qaytadi: (visited_node_ids, relevant_edge_pairs)
    """
    adjacency: Dict[str, List[Tuple[str, Edge]]] = defaultdict(list)
    for edge in graph.edges:
        adjacency[edge.source].append((edge.target, edge))
        adjacency[edge.target].append((edge.source, edge))  # undirected ham tekshiriladi

    visited_nodes = set(seed_node_ids)
    visited_edges: set = set()
    queue = deque([(nid, 0) for nid in seed_node_ids])

    while queue and len(visited_nodes) < max_nodes:
        current_id, current_depth = queue.popleft()
        if current_depth >= depth:
            continue
        for neighbor_id, edge in adjacency[current_id]:
            edge_key = (edge.source, edge.target, edge.type)
            if edge_key not in visited_edges:
                visited_edges.add(edge_key)
            if neighbor_id not in visited_nodes and len(visited_nodes) < max_nodes:
                visited_nodes.add(neighbor_id)
                queue.append((neighbor_id, current_depth + 1))

    return visited_nodes, visited_edges


# ─────────────────────────────────────────────
#  Yangi: Context builder (tartibli va ixcham)
# ─────────────────────────────────────────────

def _build_context(
    nodes_by_id: Dict[str, Node],
    edge_set: set,
    graph: Graph,
    top_k: int = 40,
) -> str:
    """
    Nodelar va edgelardan o'qilishi qulay kontekst matni yaratadi.
    top_k: maksimal element soni (context window chiqib ketmasin).
    """
    lines: List[str] = []

    # Nodelar (muhimroq entitiylar yuqorida)
    node_lines = [
        f"[Ob'ekt] {nid} | turi: {node.type} | tavsif: {node.description or '—'}"
        for nid, node in nodes_by_id.items()
    ]
    lines.extend(node_lines[: top_k // 2])

    # Edgelar (munosabatlar)
    for src, tgt, typ in list(edge_set)[: top_k // 2]:
        edge_obj = next(
            (e for e in graph.edges if e.source == src and e.target == tgt and e.type == typ),
            None,
        )
        desc = edge_obj.description if edge_obj and edge_obj.description else "—"
        lines.append(f"[Munosabat] {src} --[{typ}]--> {tgt} | izoh: {desc}")

    if not lines:
        return "Berilgan savolga mos keladigan ma'lumot grafda topilmadi."

    return "\n".join(lines)


# ─────────────────────────────────────────────
#  Asosiy funksiya
# ─────────────────────────────────────────────

def run_graph_rag(query: str, verbose: bool = False):
    # ── PARAMETRLAR ──────────────────────────
    LLM_MODEL_NAME   = "gpt-4o-mini"   # nano o'rniga — entity extraction sifatliroq
    LLM_TEMPERATURE  = 0.1
    MIN_SCORE        = 0.3             # Bu chegara ostida node/edge tushirib yuboriladi
    BFS_DEPTH        = 2               # Qo'shni tugunlarga necha qadam ketiladi
    BFS_MAX_NODES    = 30              # BFS orqali qo'shilishi mumkin bo'lgan max node
    TOP_K_CONTEXT    = 40              # LLM ga beriladigan max element soni
    # ─────────────────────────────────────────

    os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)

    # 1. Graflarni yuklash
    graphs_path = os.path.join(GRAPHS_DIR, "extracted_graphs.pkl")
    if not os.path.exists(graphs_path):
        print(f"Xatolik: {graphs_path} topilmadi.")
        return "Graflar topilmadi."

    with open(graphs_path, "rb") as f:
        all_extracted_graphs: List[Graph] = pickle.load(f)

    if verbose:
        print(f"[1] {len(all_extracted_graphs)} ta graf yuklandi.")
        print(f"[Savol] {query}")

    # 2. Entity extraction (sinonimlar ham so'raladi)
    entity_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Foydalanuvchi savolidan asosiy shaxslar, kitoblar, joylar va kalit so'zlarni ajrating. "
         "Har bir so'z uchun 1-2 ta sinonim yoki qisqartma ham qo'shing. "
         "FAQAT vergul bilan ajratilgan ro'yxat qaytaring, boshqa hech narsa yozmang."),
        ("human", "{question}")
    ])
    raw_entities = (entity_prompt | llm).invoke({"question": query}).content
    query_entities = [e.strip() for e in raw_entities.split(",") if e.strip()]
    # Token ro'yxati: har bir entityni alohida tokenlarga ajratamiz
    query_tokens = list({
        tok
        for ent in query_entities
        for tok in _normalize(ent).split()
        if len(tok) >= 3   # 2 harfli so'zlar shovqin
    })

    if verbose:
        print(f"[2] Entities: {query_entities}")
        print(f"    Tokens  : {query_tokens}")

    # 3. Scored search — barcha graflardan
    #    Har bir node va edge uchun score hisoblanadi
    scored_nodes: Dict[str, Tuple[float, Node, Graph]] = {}   # id -> (score, node, graph)
    scored_edges: List[Tuple[float, Edge, Graph]] = []

    for graph in all_extracted_graphs:
        if graph is None:
            continue
        for node in graph.nodes:
            sc = _score_node(node, query_tokens)
            if sc >= MIN_SCORE:
                # Bir xil ID bo'lsa, yuqoriroq score saqlaydi
                if node.id not in scored_nodes or sc > scored_nodes[node.id][0]:
                    scored_nodes[node.id] = (sc, node, graph)

        for edge in graph.edges:
            sc = _score_edge(edge, query_tokens)
            if sc >= MIN_SCORE:
                scored_edges.append((sc, edge, graph))

    if verbose:
        print(f"[3] Scored nodes: {len(scored_nodes)}, edges: {len(scored_edges)}")

    # 4. BFS kengaytirish — topilgan seed nodelardan qo'shni nodelarni qo'shish
    #    Har bir graf alohida kengaytiriladi (graflar orasida bog'liq emas)
    all_visited_node_ids: set = set()
    all_visited_edge_keys: set = set()

    # Har grafda seed nodelarini ajratib olamiz
    graph_seeds: Dict[int, set] = defaultdict(set)
    for node_id, (sc, node, graph) in scored_nodes.items():
        graph_seeds[id(graph)].add(node_id)

    # Edge orqali topilgan nodelarni ham seed qilamiz
    for sc, edge, graph in scored_edges:
        graph_seeds[id(graph)].add(edge.source)
        graph_seeds[id(graph)].add(edge.target)

    # Graf ob'ektlarini id → ob'ekt ko'rinishida saqlaymiz
    graph_by_id: Dict[int, Graph] = {id(g): g for g in all_extracted_graphs if g}

    for gid, seeds in graph_seeds.items():
        graph = graph_by_id.get(gid)
        if not graph:
            continue
        visited_nodes, visited_edges = _bfs_expand(
            seeds, graph, depth=BFS_DEPTH, max_nodes=BFS_MAX_NODES
        )
        all_visited_node_ids |= visited_nodes
        all_visited_edge_keys |= visited_edges

    if verbose:
        print(f"[4] BFS keyin: {len(all_visited_node_ids)} node, {len(all_visited_edge_keys)} edge")

    # 5. Kontekst uchun node ob'ektlarini yig'ish
    #    Avval scored_nodes dan, so'ng BFS qo'shganlarini ham qo'shamiz
    final_nodes: Dict[str, Node] = {nid: node for nid, (_, node, _) in scored_nodes.items()}

    for nid in all_visited_node_ids:
        if nid not in final_nodes:
            # Ushbu nodeni qaysi grafdan topish
            for graph in all_extracted_graphs:
                if not graph:
                    continue
                n = next((nd for nd in graph.nodes if nd.id == nid), None)
                if n:
                    final_nodes[nid] = n
                    break

    # Edge ob'ektlarini yig'ish
    final_edge_keys: set = all_visited_edge_keys.copy()
    for _, edge, _ in scored_edges:
        final_edge_keys.add((edge.source, edge.target, edge.type))

    # Birinchi eng relevant grafdan edge ob'ektini topamiz (context builder uchun)
    all_graphs_flat = [g for g in all_extracted_graphs if g]

    # 6. Kontekst qurish (TOP_K chegarasi bilan)
    #    Score bo'yicha nodelarni tartiblash
    sorted_nodes: Dict[str, Node] = dict(
        sorted(
            final_nodes.items(),
            key=lambda item: scored_nodes.get(item[0], (0,))[0],
            reverse=True,
        )[:TOP_K_CONTEXT // 2]
    )

    context_str = _build_context(
        nodes_by_id=sorted_nodes,
        edge_set=final_edge_keys,
        graph=all_graphs_flat[0] if all_graphs_flat else Graph(),
        top_k=TOP_K_CONTEXT,
    )

    if verbose:
        print(f"[5] Kontekst ({len(context_str)} belgi):")
        print(context_str[:800], "..." if len(context_str) > 800 else "")

    # 7. Javob generatsiya
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", """Siz "Bilim Bog'i" kutubxonasining AI kutubxonachisisiz.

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
{context}"""),
        ("human", "Savol: {question}")
    ])

    response = llm.invoke(
        final_prompt.format_messages(context=context_str, question=query)
    ).content

    if verbose:
        print(f"[6] Javob:\n{response}")

    return response

# --- Graph RAG funksiyasini sinab ko'rish ---
namuna_savol = "Otabek kim edi?"
javob = run_graph_rag(namuna_savol, verbose=False)
print(javob)

# =========== End of Graph RAG ===========
# =================== Parallel RAG ===========

"""
Parallel All-in-One RAG Agent
==============================
Yangiliklar vs asl kod:
  1. Parallel execution   — 3 ta RAG ThreadPoolExecutor bilan bir vaqtda ishlaydi
  2. Timeout              — har bir RAG uchun max kutish vaqti (60 s)
  3. Partial results      — bittasi xato bo'lsa, qolgan 2 ta bilan davom etiladi
  4. Confidence filter    — "topilmadi" / bo'sh javoblar sintezga uzatilmaydi
  5. Source tagging       — synthesis LLM qaysi RAG dan nima kelganini biladi
  6. Timed logging        — har bir RAG qancha vaqt ketganini ko'rsatadi
"""

import os
import time
import concurrent.futures
from typing import Optional

from google.colab import userdata
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# ─────────────────────────────────────────────────────────────
#  Parametrlar
# ─────────────────────────────────────────────────────────────
RAG_TIMEOUT_SECONDS = 60       # Har bir RAG uchun maksimal kutish vaqti
MIN_ANSWER_LENGTH   = 20       # Bu belgi sonidan qisqa javob "bo'sh" hisoblanadi
FALLBACK_KEYWORDS   = (        # Bu so'zlarni o'z ichiga olgan javoblar past sifatli
    "topilmadi", "bilmayman", "ma'lumot yo'q",
    "aniq ma'lumotim yo'q", "mos kelmadi",
)


# ─────────────────────────────────────────────────────────────
#  Yordamchi: javob sifatini tekshirish
# ─────────────────────────────────────────────────────────────

def _is_low_quality(answer: Optional[str]) -> bool:
    """Javob bo'sh yoki ishonchsiz ekanini aniqlaydi."""
    if not answer or len(answer.strip()) < MIN_ANSWER_LENGTH:
        return True
    lower = answer.lower()
    return any(kw in lower for kw in FALLBACK_KEYWORDS)


# ─────────────────────────────────────────────────────────────
#  Yordamchi: xavfsiz RAG chaqiruvi (timeout + xato tutish)
# ─────────────────────────────────────────────────────────────

def _safe_run(name: str, fn, query: str, verbose: bool) -> dict:
    """
    RAG funksiyasini alohida threadda ishga tushiradi.
    Qaytadi: {"name", "answer", "elapsed", "error"}
    """
    start = time.time()
    try:
        answer = fn(query, verbose=verbose)
        elapsed = round(time.time() - start, 2)
        return {"name": name, "answer": answer, "elapsed": elapsed, "error": None}
    except Exception as exc:
        elapsed = round(time.time() - start, 2)
        return {"name": name, "answer": None, "elapsed": elapsed, "error": str(exc)}


# ─────────────────────────────────────────────────────────────
#  Asosiy funksiya
# ─────────────────────────────────────────────────────────────

def run_all_in_one_rag(query: str, verbose: bool = False) -> str:

    os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.15)

    if verbose:
        print("=" * 60)
        print(f"[ALL-IN-ONE RAG] Savol: {query}")
        print(f"Parallel rejimda 3 ta RAG ishga tushirilmoqda...")
        print("=" * 60)

    # ─────────────────────────────────────────────────────────
    #  1. Parallel execution
    #     max_workers=3 → 3 thread bir vaqtda ishlaydi
    # ─────────────────────────────────────────────────────────
    tasks = [
        ("Naive RAG",    run_naive_rag),
        ("Advanced RAG", run_advanced_rag),
        ("Graph RAG",    run_graph_rag),
    ]

    results = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        # Barcha tasklar bir vaqtda submit qilinadi
        future_to_name = {
            executor.submit(_safe_run, name, fn, query, verbose): name
            for name, fn in tasks
        }

        # Timeout bilan natijalarni yig'ish
        for future in concurrent.futures.as_completed(
            future_to_name, timeout=RAG_TIMEOUT_SECONDS + 5
        ):
            name = future_to_name[future]
            try:
                result = future.result(timeout=RAG_TIMEOUT_SECONDS)
            except concurrent.futures.TimeoutError:
                result = {
                    "name": name,
                    "answer": None,
                    "elapsed": RAG_TIMEOUT_SECONDS,
                    "error": f"Timeout ({RAG_TIMEOUT_SECONDS}s)",
                }
            results[name] = result

            if verbose:
                status = "✓" if result["error"] is None else "✗"
                err_info = f" | Xato: {result['error']}" if result["error"] else ""
                print(f"  [{status}] {name} — {result['elapsed']}s{err_info}")

    # ─────────────────────────────────────────────────────────
    #  2. Confidence filter
    #     Xato yoki past sifatli javoblar tushirib yuboriladi
    # ─────────────────────────────────────────────────────────
    valid_results = {}
    skipped = []

    for name, res in results.items():
        if res["error"]:
            skipped.append(f"{name} (xato: {res['error']})")
        elif _is_low_quality(res["answer"]):
            skipped.append(f"{name} (past sifat)")
        else:
            valid_results[name] = res["answer"]

    if verbose and skipped:
        print(f"\n[Filter] Tushirilganlar: {', '.join(skipped)}")
        print(f"[Filter] Sintezga uzatiladigan: {list(valid_results.keys())}")

    # ─────────────────────────────────────────────────────────
    #  3. Fallback: hech qaysi RAG yaxshi javob bermasa
    # ─────────────────────────────────────────────────────────
    if not valid_results:
        return (
            "Kechirasiz, uchta qidiruv tizimidan ham savolingizga mos "
            "ma'lumot topilmadi. Boshqacha so'z bilan so'rash yoki "
            "mavzuni aniqlashtirish yordam berishi mumkin."
        )

    # ─────────────────────────────────────────────────────────
    #  4. Synthesis
    #     Faqat valid javoblar uzatiladi; har biri teglangan
    # ─────────────────────────────────────────────────────────
    answers_block = "\n\n".join(
        f"[{name}]\n{answer}"
        for name, answer in valid_results.items()
    )

    source_count = len(valid_results)
    source_names = ", ".join(valid_results.keys())

    synthesis_prompt = ChatPromptTemplate.from_messages([
        ("system", f"""Siz kutubxona AI agentisiz. Sizga {source_count} ta qidiruv tizimidan javoblar keldi: {source_names}.

## Vazifa:
Ushbu javoblarni tahlil qilib, foydalanuvchi uchun yagona, ixcham va aniq javob tuzing.

## Qoidalar:
1. Bir nechta manbada bir xil ma'lumot bo'lsa — faqat bir marta yozing.
2. Har xil ma'lumotlar to'ldiruvchi bo'lsa — barchasini birlashtiring.
3. Ziddiyatli ma'lumot bo'lsa — ishonchliroq manbani ustun qo'ying.
4. Javobni o'zbek tilida, ravon va samimiy tarzda yozing.
5. Agar kitob haqida so'ralgan bo'lsa, uni o'qishga undovchi 1 jumla qo'shing.

## Qidiruv tizimlari javobi:
{{answers}}"""),
        ("human", "Savol: {{question}}")
    ])

    # format_messages da jingalak qavslar ikkilantirilgan, shuning uchun to'g'ridan format
    final_answer = llm.invoke([
        {
            "role": "system",
            "content": (
                f"Siz kutubxona AI agentisiz. Sizga {source_count} ta qidiruv tizimidan "
                f"javoblar keldi: {source_names}.\n\n"
                "## Vazifa:\n"
                "Ushbu javoblarni tahlil qilib, foydalanuvchi uchun yagona, ixcham va aniq javob tuzing.\n\n"
                "## Qoidalar:\n"
                "1. Bir nechta manbada bir xil ma'lumot bo'lsa — faqat bir marta yozing.\n"
                "2. Har xil ma'lumotlar to'ldiruvchi bo'lsa — barchasini birlashtiring.\n"
                "3. Ziddiyatli ma'lumot bo'lsa — ishonchliroq manbani ustun qo'ying.\n"
                "4. Javobni o'zbek tilida, ravon va samimiy tarzda yozing.\n"
                "5. Agar kitob haqida so'ralgan bo'lsa, uni o'qishga undovchi 1 jumla qo'shing.\n\n"
                f"## Qidiruv tizimlari javobi:\n{answers_block}"
            ),
        },
        {"role": "user", "content": f"Savol: {query}"},
    ]).content

    if verbose:
        total_time = max(r["elapsed"] for r in results.values())
        seq_time   = sum(r["elapsed"] for r in results.values())
        print(f"\n[Vaqt] Parallel: ~{total_time}s | Ketma-ket bo'lganda: ~{seq_time:.1f}s")
        print(f"[Tejash] ~{seq_time - total_time:.1f}s tezroq\n")
        print(f"[Javob]\n{final_answer}")

    return final_answer

# --- All-in-One RAG funksiyasini sinab ko'rish ---
namuna_savol_all = "Jimjitlik romaidagi qaysi qahramon uyni portlatib yubordi? nima uchun?"
javob_all = run_all_in_one_rag(namuna_savol_all, verbose=False)
print("\n\n--- YAKUNIY ALL-IN-ONE JAVOB ---")
print(javob_all)