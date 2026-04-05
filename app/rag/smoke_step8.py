"""
Smoke test — Step 8: chat orchestration.

Checks:
1. Ambiguous query asks for clarification.
2. One-turn clarification is merged and answered with citations.
3. Unsupported query returns insufficient-data response.
4. Specific query returns grounded answer with citations.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import settings
from app.rag.chat_pipeline import ERPChatOrchestrator
from app.rag.doc_builder import build_erp_documents
from app.rag.vector_store import build_index, get_embeddings, load_index, save_index


def _print_response(label: str, r) -> None:
    print(f"\n--- {label} ---")
    print(f"conversation_id: {r.conversation_id}")
    print(f"needs_clarification: {r.needs_clarification}")
    print(f"insufficient_data: {r.insufficient_data}")
    print(f"confidence: {r.confidence}")
    if r.clarification_question:
        print(f"clarification_question: {r.clarification_question}")
    print(f"answer: {r.answer[:220]}{'...' if len(r.answer) > 220 else ''}")
    print(f"citations: {len(r.citations)}")
    for c in r.citations[:3]:
        print(f"  - [{c.dataset}:{c.record_id}] score={c.score}")


def _get_or_build_index():
    embed = get_embeddings(prefer_ollama=True)
    idx_dir = Path(settings.faiss_index_dir)

    if (idx_dir / "index.faiss").exists() and (idx_dir / "index.pkl").exists():
        return load_index(idx_dir, embed)

    docs = build_erp_documents("data/clean")
    idx = build_index(docs, embed)
    save_index(idx, idx_dir)
    return idx


def main() -> None:
    index = _get_or_build_index()
    chat = ERPChatOrchestrator(vector_index=index, top_k=5)

    # 1) Ambiguous
    r1 = chat.ask("Give me status update")
    _print_response("Test 1: ambiguous", r1)
    assert r1.needs_clarification is True
    assert r1.clarification_question is not None

    # 2) Clarification turn
    r2 = chat.ask(
        "Inventory for Servo Motor this month",
        conversation_id=r1.conversation_id,
    )
    _print_response("Test 2: clarification resolved", r2)
    assert r2.needs_clarification is False
    assert r2.insufficient_data is False
    assert len(r2.citations) > 0

    # 3) Unsupported / out-of-domain
    r3 = chat.ask("What is the weather in Tokyo tomorrow?")
    _print_response("Test 3: unsupported", r3)
    assert r3.insufficient_data is True

    # 4) Specific query
    r4 = chat.ask("What is the current stock level of Servo Motor?")
    _print_response("Test 4: specific", r4)
    assert r4.needs_clarification is False
    assert len(r4.citations) > 0

    print("\nAll Step 8 smoke tests passed.")


if __name__ == "__main__":
    main()
