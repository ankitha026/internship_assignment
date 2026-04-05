"""
Smoke test — Step 7: Embeddings + FAISS index build.

Tests:
  1. get_embeddings() returns a usable embedding model
  2. build_index() embeds 1162 docs and builds a FAISS index
  3. save_index() writes index files to .cache/faiss/
  4. load_index() reloads the index from disk
  5. search() returns ranked, relevant results for representative queries
"""

import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.rag.doc_builder import build_erp_documents
from app.rag.vector_store import (
    build_index,
    get_embeddings,
    load_index,
    save_index,
    search,
)
from app.config import settings

CLEAN_DIR = Path("data/clean")
INDEX_DIR = Path(settings.faiss_index_dir)

QUERIES = [
    "What is the current stock level of Servo Motor?",
    "Which employee tasks are overdue or pending?",
    "Show me high-value commission records",
    "Sales of CNC Machine in recent months",
]


def _sep(label: str) -> None:
    print(f"\n{'─' * 50}")
    print(f"  {label}")
    print("─" * 50)


def main() -> None:
    # ------------------------------------------------------------------ #
    # Test 1: embedding model                                              #
    # ------------------------------------------------------------------ #
    _sep("Test 1: get_embeddings()")
    embeddings = get_embeddings(prefer_ollama=True)
    print(f"  model type : {type(embeddings).__name__}")

    probe = embeddings.embed_query("hello world")
    print(f"  embed dim  : {len(probe)}")
    assert len(probe) > 0, "Embedding returned empty vector"
    print("  PASS")

    # ------------------------------------------------------------------ #
    # Test 2: build index                                                  #
    # ------------------------------------------------------------------ #
    _sep("Test 2: build_index()")
    docs = build_erp_documents(CLEAN_DIR)
    print(f"  documents  : {len(docs)}")
    assert len(docs) > 0, "No documents to index"

    index = build_index(docs, embeddings)
    total = index.index.ntotal
    dim = index.index.d
    print(f"  index size : {total} vectors")
    print(f"  vector dim : {dim}")
    assert total == len(docs), f"Expected {len(docs)} vectors, got {total}"
    print("  PASS")

    # ------------------------------------------------------------------ #
    # Test 3: save index                                                   #
    # ------------------------------------------------------------------ #
    _sep("Test 3: save_index()")
    save_index(index, INDEX_DIR)
    faiss_file = INDEX_DIR / "index.faiss"
    pkl_file = INDEX_DIR / "index.pkl"
    assert faiss_file.exists(), f"Missing {faiss_file}"
    assert pkl_file.exists(), f"Missing {pkl_file}"
    size_kb = faiss_file.stat().st_size // 1024
    print(f"  saved to   : {INDEX_DIR}")
    print(f"  index.faiss: {size_kb} KB")
    print("  PASS")

    # ------------------------------------------------------------------ #
    # Test 4: load index                                                   #
    # ------------------------------------------------------------------ #
    _sep("Test 4: load_index()")
    loaded = load_index(INDEX_DIR, embeddings)
    assert loaded.index.ntotal == total, "Loaded index size mismatch"
    print(f"  reloaded   : {loaded.index.ntotal} vectors")
    print("  PASS")

    # ------------------------------------------------------------------ #
    # Test 5: search                                                       #
    # ------------------------------------------------------------------ #
    _sep("Test 5: search() — sample queries")
    for query in QUERIES:
        results = search(loaded, query, k=3)
        print(f"\n  Q: {query!r}")
        for r in results:
            print(f"    [{r.rank}] score={r.score:.4f}  dataset={r.metadata.get('dataset')}")
            print(f"         {r.content[:100]}…")
        assert len(results) == 3, f"Expected 3 results, got {len(results)}"

    print("\n  PASS")

    # ------------------------------------------------------------------ #
    # Summary                                                              #
    # ------------------------------------------------------------------ #
    _sep("Summary")
    print(f"  docs_indexed    : {total}")
    print(f"  vector_dim      : {dim}")
    print(f"  embed_model     : {type(embeddings).__name__}")
    print(f"  index_saved_to  : {INDEX_DIR}")
    print(f"  queries_tested  : {len(QUERIES)}")
    print("\n  ALL TESTS PASSED")


if __name__ == "__main__":
    main()
