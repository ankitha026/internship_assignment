from __future__ import annotations

"""
Step 7 — Embeddings + FAISS vector index.

Public API
----------
get_embeddings(prefer_ollama=True) -> Embeddings
    Returns an embedding model. Tries OllamaEmbeddings first; falls back to
    HuggingFaceEmbeddings (all-MiniLM-L6-v2, runs fully offline) if Ollama
    is not reachable.

build_index(docs, embeddings) -> FAISS
    Embeds a list of ERPDocument objects and builds an in-memory FAISS index.

save_index(index, save_dir) -> None
    Persists an index to disk so it can be reloaded without re-embedding.

load_index(save_dir, embeddings) -> FAISS
    Loads a previously saved index from disk.

search(index, query, k=5) -> list[SearchResult]
    Similarity search returning the top-k results with content, metadata,
    and a cosine-distance score.
"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag.doc_builder import ERPDocument

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding model selection
# ---------------------------------------------------------------------------

_OLLAMA_EMBED_MODEL = "nomic-embed-text"
_HF_EMBED_MODEL = "all-MiniLM-L6-v2"


def get_embeddings(prefer_ollama: bool = True) -> Embeddings:
    """
    Return an embedding model.

    Precedence:
      1. OllamaEmbeddings(nomic-embed-text)  — requires Ollama running locally
      2. HuggingFaceEmbeddings(all-MiniLM-L6-v2) — fully offline fallback

    Parameters
    ----------
    prefer_ollama : bool
        When False, skip the Ollama probe and use HuggingFace directly.
    """
    if prefer_ollama and _ollama_has_model(_OLLAMA_EMBED_MODEL):
        logger.info("Using OllamaEmbeddings (model=%s)", _OLLAMA_EMBED_MODEL)
        from langchain_ollama import OllamaEmbeddings  # type: ignore
        return OllamaEmbeddings(model=_OLLAMA_EMBED_MODEL)  # type: ignore[return-value]

    logger.info(
        "Ollama unavailable or embedding model missing — using HuggingFaceEmbeddings (model=%s)",
        _HF_EMBED_MODEL,
    )
    from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore
    return HuggingFaceEmbeddings(model_name=_HF_EMBED_MODEL)  # type: ignore[return-value]



def _ollama_is_reachable() -> bool:
    """Return True only if the Ollama server responds within 2 seconds."""
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def _ollama_has_model(model_name: str) -> bool:
    """Return True only when Ollama is reachable and the model is available locally."""
    if not _ollama_is_reachable():
        return False
    try:
        import httpx

        r = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        if r.status_code != 200:
            return False
        payload = r.json()
        names = [m.get("name", "") for m in payload.get("models", [])]
        return any(name == model_name or name.startswith(f"{model_name}:") for name in names)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Index operations
# ---------------------------------------------------------------------------

def build_index(docs: list[ERPDocument], embeddings: Embeddings) -> FAISS:
    """
    Embed *docs* and build an in-memory FAISS index.

    Parameters
    ----------
    docs : list[ERPDocument]
        Documents produced by doc_builder.build_erp_documents().
    embeddings : Embeddings
        Model returned by get_embeddings().

    Returns
    -------
    FAISS
        LangChain FAISS vectorstore with all documents loaded.
    """
    if not docs:
        raise ValueError("docs list is empty — nothing to index")

    lc_docs = [Document(page_content=d.page_content, metadata=d.metadata) for d in docs]
    logger.info("Building FAISS index for %d documents…", len(lc_docs))
    index = FAISS.from_documents(lc_docs, embeddings)
    logger.info("FAISS index built (dim=%d)", index.index.d)
    return index


def save_index(index: FAISS, save_dir: str | Path) -> None:
    """
    Persist the FAISS index to *save_dir*.

    Overwrites any existing index at that path.

    Parameters
    ----------
    index : FAISS
        Vectorstore to persist.
    save_dir : str | Path
        Directory that will contain index.faiss and index.pkl.
    """
    save_path = Path(save_dir)
    if save_path.exists():
        shutil.rmtree(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    index.save_local(str(save_path))
    logger.info("FAISS index saved to %s", save_path)


def load_index(save_dir: str | Path, embeddings: Embeddings) -> FAISS:
    """
    Load a FAISS index from disk.

    Parameters
    ----------
    save_dir : str | Path
        Directory previously written by save_index().
    embeddings : Embeddings
        Must be the *same* model used when the index was built.

    Returns
    -------
    FAISS
        Ready-to-query vectorstore.
    """
    save_path = Path(save_dir)
    if not save_path.exists():
        raise FileNotFoundError(f"No FAISS index found at {save_path}")
    index = FAISS.load_local(
        str(save_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # Guard against stale indices built with a different embedding backend.
    probe_dim = len(embeddings.embed_query("dimension probe"))
    index_dim = int(index.index.d)
    if index_dim != probe_dim:
        raise ValueError(
            "FAISS index dimension mismatch: "
            f"index_dim={index_dim}, embedding_dim={probe_dim}. "
            "Rebuild index with current embedding model."
        )

    logger.info("FAISS index loaded from %s (docs=%d)", save_path, index.index.ntotal)
    return index


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    """A single similarity-search hit."""
    content: str
    metadata: dict[str, Any]
    score: float          # lower = more similar (L2 distance)
    rank: int             # 1-based


def search(index: FAISS, query: str, k: int = 5) -> list[SearchResult]:
    """
    Similarity search against the FAISS index.

    Parameters
    ----------
    index : FAISS
        Vectorstore returned by build_index() or load_index().
    query : str
        Natural-language question or keyword string.
    k : int
        Number of results to return.

    Returns
    -------
    list[SearchResult]
        Top-k results sorted by ascending distance (most similar first).
    """
    if not query.strip():
        raise ValueError("query must not be empty")

    results = index.similarity_search_with_score(query, k=k)
    return [
        SearchResult(
            content=doc.page_content,
            metadata=doc.metadata,
            score=round(float(score), 4),
            rank=i + 1,
        )
        for i, (doc, score) in enumerate(results)
    ]
