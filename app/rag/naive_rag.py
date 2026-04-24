"""
Naive RAG — dense FAISS retrieval with a simple stuff-chain.
"""

import os
from typing import Iterator

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

from app.core.config import VECTORS_DIR, EMBED_MODEL_NAME, OPENAI_API_KEY

# ── Parameters ───────────────────────────────────────────────────────────────
LLM_MODEL_NAME: str = "gpt-4o-mini"
LLM_TEMPERATURE: float = 0.2
RETRIEVER_K: int = 3

SYSTEM_PROMPT: str = """Siz "Bilim Bog'i" kutubxonasining AI kutubxonachisisiz — kitoblar, adabiyot va ilm-fan bo'yicha chuqur bilimga ega, samimiy va ilhomli yordamchi.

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
{context}"""


def _load_retriever():
    """Load FAISS vector store and return a retriever."""
    faiss_index_path = os.path.join(VECTORS_DIR, "vectors")
    if not os.path.exists(faiss_index_path):
        raise FileNotFoundError(f"FAISS index not found: {faiss_index_path}")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    vectorstore = FAISS.load_local(
        faiss_index_path, embeddings, allow_dangerous_deserialization=True
    )
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})


def run_naive_rag(query: str, verbose: bool = False) -> str:
    """Run Naive RAG and return the full answer string."""
    retriever = _load_retriever()
    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE, api_key = OPENAI_API_KEY)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Savol: {input}"),
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    if verbose:
        print(f"\n[Naive RAG] Query: {query}")

    response = retrieval_chain.invoke({"input": query})

    if verbose:
        for i, doc in enumerate(response.get("context", [])):
            print(f"  Chunk {i+1}: {doc.page_content[:200]}...")

    return response["answer"]


def stream_naive_rag(query: str) -> Iterator[str]:
    """Run Naive RAG and yield answer tokens for streaming."""
    retriever = _load_retriever()
    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE, streaming=True)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Savol: {input}"),
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    for chunk in retrieval_chain.stream({"input": query}):
        if "answer" in chunk and chunk["answer"]:
            yield chunk["answer"]
