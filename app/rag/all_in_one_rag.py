"""
All-in-One RAG — runs Naive, Advanced, and Graph RAG in parallel via
ThreadPoolExecutor, filters low-quality answers, then synthesizes a single
unified response with an LLM.
"""

import os
import time
import concurrent.futures
from typing import Optional, Iterator

from langchain_openai import ChatOpenAI

from app.rag.naive_rag import run_naive_rag
from app.rag.advanced_rag import run_advanced_rag
from app.rag.graph_rag import run_graph_rag

# ── Parameters ───────────────────────────────────────────────────────────────
LLM_MODEL_NAME: str = "gpt-4o-mini"
LLM_TEMPERATURE: float = 0.15
RAG_TIMEOUT_SECONDS: int = 60
MIN_ANSWER_LENGTH: int = 20
FALLBACK_KEYWORDS: tuple = (
    "topilmadi", "bilmayman", "ma'lumot yo'q",
    "aniq ma'lumotim yo'q", "mos kelmadi",
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_low_quality(answer: Optional[str]) -> bool:
    """Return True if the answer is empty or matches fallback keywords."""
    if not answer or len(answer.strip()) < MIN_ANSWER_LENGTH:
        return True
    lower = answer.lower()
    return any(kw in lower for kw in FALLBACK_KEYWORDS)


def _safe_run(name: str, fn, query: str, verbose: bool) -> dict:
    """Run a RAG function safely; catch exceptions and measure elapsed time."""
    start = time.time()
    try:
        answer = fn(query, verbose=verbose)
        return {"name": name, "answer": answer, "elapsed": round(time.time() - start, 2), "error": None}
    except Exception as exc:
        return {"name": name, "answer": None, "elapsed": round(time.time() - start, 2), "error": str(exc)}


def _build_synthesis_prompt(valid_results: dict) -> str:
    source_count = len(valid_results)
    source_names = ", ".join(valid_results.keys())
    answers_block = "\n\n".join(
        f"[{name}]\n{answer}" for name, answer in valid_results.items()
    )
    return (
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
    )


def _run_parallel(query: str, verbose: bool) -> dict:
    """Run all three RAG systems in parallel; return {name: answer} for valid results."""
    tasks = [
        ("Naive RAG", run_naive_rag),
        ("Advanced RAG", run_advanced_rag),
        ("Graph RAG", run_graph_rag),
    ]

    raw_results: dict = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_to_name = {
            executor.submit(_safe_run, name, fn, query, verbose): name
            for name, fn in tasks
        }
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
            raw_results[name] = result

            if verbose:
                status = "✓" if result["error"] is None else "✗"
                err_info = f" | Error: {result['error']}" if result["error"] else ""
                print(f"  [{status}] {name} — {result['elapsed']}s{err_info}")

    valid_results = {
        name: res["answer"]
        for name, res in raw_results.items()
        if not res["error"] and not _is_low_quality(res["answer"])
    }
    return valid_results


def run_all_in_one_rag(query: str, verbose: bool = False) -> str:
    """Run all RAG systems in parallel and synthesize a single answer."""
    if verbose:
        print(f"[ALL-IN-ONE RAG] Query: {query}")
        print("Launching 3 RAG systems in parallel...")

    valid_results = _run_parallel(query, verbose)

    if not valid_results:
        return (
            "Kechirasiz, uchta qidiruv tizimidan ham savolingizga mos "
            "ma'lumot topilmadi. Boshqacha so'z bilan so'rash yoki "
            "mavzuni aniqlashtirish yordam berishi mumkin."
        )

    llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)
    system_prompt = _build_synthesis_prompt(valid_results)

    return llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Savol: {query}"},
    ]).content


def stream_all_in_one_rag(query: str) -> Iterator[str]:
    """Run all RAG systems in parallel then stream the synthesized answer."""
    valid_results = _run_parallel(query, verbose=False)

    if not valid_results:
        yield (
            "Kechirasiz, uchta qidiruv tizimidan ham savolingizga mos "
            "ma'lumot topilmadi."
        )
        return

    llm_streaming = ChatOpenAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE, streaming=True)
    system_prompt = _build_synthesis_prompt(valid_results)

    for chunk in llm_streaming.stream([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Savol: {query}"},
    ]):
        if chunk.content:
            yield chunk.content
