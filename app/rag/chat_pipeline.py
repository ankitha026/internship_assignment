from __future__ import annotations

"""
Step 8 — Chat orchestration with clarification and anti-hallucination guardrails.

Design goals:
- Ask a clarifying question when the user query is ambiguous.
- Retrieve top-k ERP documents from FAISS.
- Answer only from retrieved context (no guessing).
- Return explicit insufficient-data responses when evidence is weak.
- Include citations and confidence score in every final answer.
- Support one pending clarification turn per conversation.
"""

from dataclasses import dataclass, field
import logging
import re
from typing import Any
from uuid import uuid4

import httpx
import pandas as pd

from app.config import settings
from app.data.api_layer import CANONICAL_PRODUCTS
from app.rag.query_engine import QueryEngine
from app.rag.vector_store import SearchResult, search

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    dataset: str
    record_id: str
    score: float
    snippet: str


@dataclass
class ChatResponse:
    conversation_id: str
    answer: str
    confidence: str
    citations: list[Citation] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    insufficient_data: bool = False


@dataclass
class _PendingClarification:
    original_query: str
    question: str


class ERPChatOrchestrator:
    """Retrieval-grounded chat service with one-turn clarification memory."""

    _HISTORY_DEPTH = 3  # how many (query, answer) pairs to keep per conversation

    def __init__(self, vector_index: Any, top_k: int = 5) -> None:
        self.vector_index = vector_index
        self.top_k = top_k
        self._pending: dict[str, _PendingClarification] = {}
        # Per-conversation history: conv_id → [(query, answer), ...]
        self._history: dict[str, list[tuple[str, str]]] = {}
        self._query_engine = QueryEngine()
        self._llm = self._build_llm_if_available()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, query: str, conversation_id: str | None = None) -> ChatResponse:
        conv_id = conversation_id or str(uuid4())
        query = query.strip()
        if not query:
            return ChatResponse(
                conversation_id=conv_id,
                answer="Please provide a question.",
                confidence="low",
                insufficient_data=True,
            )

        # ── Contextual follow-up resolution ─────────────────────────────────
        query = self._resolve_contextual_query(query, conv_id)

        skip_ambiguity_check = False
        if conv_id in self._pending:
            # If user replies with a clear domain cue (e.g., "employee task"),
            # treat it as a valid clarification answer and avoid re-asking.
            if self._mentions_any_domain(query):
                skip_ambiguity_check = True
            query = self._merge_with_pending(conv_id, query)

        if not skip_ambiguity_check:
            ambiguity = self._ambiguity_reason(query)
            if ambiguity:
                question = self._build_clarification_question(query, ambiguity)
                self._pending[conv_id] = _PendingClarification(
                    original_query=query,
                    question=question,
                )
                return ChatResponse(
                    conversation_id=conv_id,
                    answer="I need one clarification before I answer.",
                    confidence="low",
                    needs_clarification=True,
                    clarification_question=question,
                )

        # ── Structured query engine (aggregation, ranking, filter, etc.) ─────
        structured = self._query_engine.try_answer(query)
        if structured is not None:
            resp = ChatResponse(
                conversation_id=conv_id,
                answer=structured.answer,
                confidence=structured.confidence,
                citations=[],
                insufficient_data=False,
            )
            self._save_history(conv_id, query, structured.answer)
            return resp

        raw_hits = search(self.vector_index, query, k=max(self.top_k * 4, 20))
        filtered_hits = self._filter_hits_for_query(query, raw_hits)
        hits = (filtered_hits or raw_hits)[: self.top_k]
        citations = self._to_citations(hits[:3])
        insufficient = self._is_insufficient(hits)
        confidence = self._confidence_from_hits(hits)

        if insufficient:
            structured = self._structured_inventory_answer(query, conv_id)
            if structured is not None:
                self._save_history(conv_id, query, structured.answer)
                return structured
            resp = ChatResponse(
                conversation_id=conv_id,
                answer=(
                    "I do not have enough reliable ERP evidence to answer that safely. "
                    "Please rephrase with a specific product, employee, dataset, or date range."
                ),
                confidence="low",
                citations=citations,
                insufficient_data=True,
            )
            self._save_history(conv_id, query, resp.answer)
            return resp

        answer = self._generate_grounded_answer(query, hits)
        answer_lower = answer.lower().strip()
        answer_signals_insufficient = (
            answer_lower.startswith("i do not have enough evidence")
            or answer_lower.startswith("i do not have enough reliable erp evidence")
            or answer_lower.startswith("insufficient data")
            or "insufficient_data" in answer_lower
        )

        if answer_signals_insufficient:
            structured = self._structured_inventory_answer(query, conv_id)
            if structured is not None:
                self._save_history(conv_id, query, structured.answer)
                return structured

        resp = ChatResponse(
            conversation_id=conv_id,
            answer=answer,
            confidence="low" if answer_signals_insufficient else confidence,
            citations=citations,
            insufficient_data=answer_signals_insufficient,
        )
        self._save_history(conv_id, query, answer)
        return resp

    # ------------------------------------------------------------------
    # Conversation history
    # ------------------------------------------------------------------

    def _save_history(self, conv_id: str, query: str, answer: str) -> None:
        history = self._history.setdefault(conv_id, [])
        history.append((query, answer))
        # Keep only the most recent N turns
        if len(history) > self._HISTORY_DEPTH:
            history[:] = history[-self._HISTORY_DEPTH:]

    def _last_query(self, conv_id: str) -> str | None:
        history = self._history.get(conv_id, [])
        return history[-1][0] if history else None

    # ------------------------------------------------------------------
    # Contextual follow-up resolution (query 15 — conversational)
    # ------------------------------------------------------------------

    # Patterns that signal the user is refining or following up on a prior query
    _FOLLOWUP_PATTERNS = re.compile(
        r"^(what about|and for|only for|show (only|for|me)|filter by|"
        r"how about|just for|now for|same for|for that|more details?|"
        r"expand|drill down|show details?)[\s,]+",
        re.IGNORECASE,
    )
    _TIME_REFINE = re.compile(
        r"^(what about |and for |how about )?(last \d+ days?|last week|last month|"
        r"this month|this week|last year|this year|recent)",
        re.IGNORECASE,
    )

    def _resolve_contextual_query(self, query: str, conv_id: str) -> str:
        """
        Detect follow-up phrasing and merge with the previous query so that
        short contextual queries like 'What about last month?' or
        'Only for Servo Motor' resolve correctly without re-triggering
        the ambiguity check.
        """
        last = self._last_query(conv_id)
        if last is None:
            return query

        q = query.strip()

        # Short time-refinement: "What about last month?" → reuse last query + date
        if self._TIME_REFINE.match(q) and len(q.split()) <= 6:
            return f"{last} {q}"

        # Explicit follow-up prefix: "Only for Servo Motor", "Show details for that"
        if self._FOLLOWUP_PATTERNS.match(q):
            suffix = self._FOLLOWUP_PATTERNS.sub("", q).strip()
            return f"{last} {suffix}"

        return query

    # ------------------------------------------------------------------
    # Clarification
    # ------------------------------------------------------------------

    def _merge_with_pending(self, conversation_id: str, clarification_text: str) -> str:
        pending = self._pending.pop(conversation_id)
        return f"{pending.original_query}. Clarification: {clarification_text}."

    def _ambiguity_reason(self, query: str) -> str | None:
        q = query.lower()
        tokens = q.split()
        has_domain = self._mentions_any_domain(q)

        # Keep this narrow so domain-intent queries like "employee task"
        # can proceed without repeated clarification loops.
        if len(tokens) <= 2 and not has_domain:
            return "query_too_short"

        # Only flag multiple_domains when user mentions two *distinct* datasets AND
        # there is no product anchor — cross-dataset questions are valid LLM queries.
        # Count unique domain categories (not singular+plural separately).
        domain_hits = sum([
            any(t in q for t in ["sale", "sales"]),
            "inventory" in q,
            any(t in q for t in ["task", "tasks"]),
            any(t in q for t in ["commission", "commissions"]),
        ])
        has_product_anchor = self._extract_product_from_query(query) is not None
        if domain_hits >= 2 and not has_product_anchor:
            return "multiple_domains"

        # Use word boundary so "it" does not match inside "situation", "item" etc.
        # Reuse has_domain (which already covers stock/reorder/sale/employee).
        if re.search(r"\b(this|that|it)\b", q) and not has_domain:
            return "pronoun_without_anchor"

        # "update" and "report" alone signal ambiguity; "show", "give", "details"
        # are normal phrasing in well-formed questions and should not fire.
        generic_intents = ["status", "update", "report"]
        if any(word in q for word in generic_intents):
            if has_domain:
                return None
            # A canonical product name, employee name, digit, or explicit anchor
            # is enough to make the query unambiguous.
            has_anchor = (
                any(ch.isdigit() for ch in q)
                or has_product_anchor
                or any(
                    re.search(rf"\b{re.escape(term)}\b", q)
                    for term in ["employee", "period", "date", "product"]
                )
            )
            if not has_anchor:
                return "missing_anchor"

        return None

    def _mentions_any_domain(self, text: str) -> bool:
        t = text.lower()
        return any(term in t for term in [
            "sales", "inventory", "task", "tasks", "commission", "commissions",
            "stock", "reorder", "sale", "employee",
        ])

    def _build_clarification_question(self, query: str, reason: str) -> str:
        if reason == "multiple_domains":
            return (
                "Do you want sales, inventory, employee tasks, or commissions? "
                "Also share product/employee/date filters if any."
            )
        if reason == "query_too_short":
            return "Please add domain + entity. Example: 'Inventory status for Servo Motor this week'."
        if reason == "pronoun_without_anchor":
            return "What does 'it/this/that' refer to? Share the dataset and product/employee name."
        return "Please specify dataset (sales/inventory/tasks/commissions) and at least one filter."

    # ------------------------------------------------------------------
    # Evidence and confidence
    # ------------------------------------------------------------------

    def _normalize_key(self, text: str) -> str:
        return "".join(ch for ch in text.lower() if ch.isalnum())

    def _extract_product_from_query(self, query: str) -> str | None:
        q = query.lower()
        q_key = self._normalize_key(q)

        for product in CANONICAL_PRODUCTS:
            if self._normalize_key(product) in q_key:
                return product

        q_tokens = set(re.findall(r"[a-z0-9]+", q))
        for product in CANONICAL_PRODUCTS:
            p_tokens = set(re.findall(r"[a-z0-9]+", product.lower()))
            if p_tokens and p_tokens.issubset(q_tokens):
                return product
        return None

    def _dataset_candidates_from_query(self, query: str) -> set[str]:
        q = query.lower()
        candidates: set[str] = set()
        if any(term in q for term in ["inventory", "stock", "reorder", "threshold"]):
            candidates.add("inventory")
        if any(term in q for term in ["sale", "sales", "revenue", "quantity"]):
            candidates.add("sales")
        if any(term in q for term in ["task", "tasks", "deadline", "employee"]):
            candidates.add("employee_tasks")
        if any(term in q for term in ["commission", "commissions", "earned", "period"]):
            candidates.add("commissions")
        return candidates

    def _filter_hits_for_query(self, query: str, hits: list[SearchResult]) -> list[SearchResult]:
        if not hits:
            return hits

        filtered = hits
        dataset_candidates = self._dataset_candidates_from_query(query)
        if dataset_candidates:
            dataset_hits = [
                h for h in filtered
                if str(h.metadata.get("dataset", "")).lower() in dataset_candidates
            ]
            if dataset_hits:
                filtered = dataset_hits

        product = self._extract_product_from_query(query)
        if product:
            product_hits = [
                h for h in filtered
                if str(h.metadata.get("product", "")).lower() == product.lower()
            ]
            if product_hits:
                filtered = product_hits

        return filtered

    def _extract_date_from_query(self, query: str) -> str | None:
        m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", query)
        return m.group(1) if m else None

    def _structured_inventory_answer(self, query: str, conversation_id: str) -> ChatResponse | None:
        q = query.lower()
        if not any(term in q for term in ["inventory", "stock", "reorder", "threshold"]):
            return None

        product = self._extract_product_from_query(query)
        if not product:
            return None

        try:
            df = pd.read_csv("data/clean/inventory.csv")
        except Exception:
            return None

        if "product" not in df.columns:
            return None

        subset = df[df["product"].astype(str).str.lower() == product.lower()].copy()
        if subset.empty:
            return None

        subset["last_updated"] = pd.to_datetime(subset["last_updated"], errors="coerce")
        target_date = self._extract_date_from_query(query)
        if target_date:
            target_dt = pd.to_datetime(target_date, errors="coerce")
            if pd.notna(target_dt):
                day_rows = subset[subset["last_updated"].dt.date == target_dt.date()]
                if not day_rows.empty:
                    subset = day_rows

        subset = subset.sort_values("last_updated", ascending=False)
        row = subset.iloc[0]

        inv_id = int(row.get("inventory_id")) if pd.notna(row.get("inventory_id")) else ""
        stock = float(row.get("stock_level")) if pd.notna(row.get("stock_level")) else None
        threshold = float(row.get("reorder_threshold")) if pd.notna(row.get("reorder_threshold")) else None
        updated = row.get("last_updated")
        updated_text = updated.strftime("%Y-%m-%d") if pd.notna(updated) else "unknown date"

        if stock is None or threshold is None:
            return None

        below = stock < threshold
        answer = (
            f"For {product}, stock level is {int(stock)} and reorder threshold is {int(threshold)} "
            f"as of {updated_text} (inventory record {inv_id}). "
            f"Below reorder threshold: {'yes' if below else 'no'}."
        )

        citation = Citation(
            dataset="inventory",
            record_id=str(inv_id),
            score=0.0,
            snippet=(
                f"Inventory record {inv_id}: {product} — stock level {int(stock)}, "
                f"reorder threshold {int(threshold)}, last updated {updated_text}."
            ),
        )

        return ChatResponse(
            conversation_id=conversation_id,
            answer=answer,
            confidence="high",
            citations=[citation],
            insufficient_data=False,
        )

    def _is_insufficient(self, hits: list[SearchResult]) -> bool:
        if not hits:
            return True
        # Lower is better. Above this threshold tends to be weak semantic match.
        return hits[0].score > 1.25

    def _confidence_from_hits(self, hits: list[SearchResult]) -> str:
        if not hits:
            return "low"
        best = hits[0].score
        if best <= 0.65:
            return "high"
        if best <= 1.0:
            return "medium"
        return "low"

    def _to_citations(self, hits: list[SearchResult]) -> list[Citation]:
        output: list[Citation] = []
        for h in hits:
            output.append(
                Citation(
                    dataset=str(h.metadata.get("dataset", "unknown")),
                    record_id=str(h.metadata.get("record_id", "")),
                    score=h.score,
                    snippet=h.content[:180],
                )
            )
        return output

    # ------------------------------------------------------------------
    # Answer generation
    # ------------------------------------------------------------------

    def _build_llm_if_available(self) -> Any | None:
        if not self._ollama_reachable():
            return None
        try:
            from langchain_ollama import ChatOllama

            return ChatOllama(
                base_url=settings.ollama_base_url,
                model=settings.llm_model,
                temperature=0,
            )
        except Exception:
            return None

    def _ollama_reachable(self) -> bool:
        try:
            r = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False

    def _generate_grounded_answer(self, query: str, hits: list[SearchResult]) -> str:
        context = "\n".join(
            f"[{i + 1}] {h.content}" for i, h in enumerate(hits[:5])
        )

        if self._llm is None:
            return self._extractive_fallback_answer(hits)

        prompt = (
            "You are an ERP assistant. Use ONLY the provided context.\n"
            "If context is insufficient, answer exactly: INSUFFICIENT_DATA\n"
            "Do not invent facts. Keep answer concise.\n\n"
            f"User question: {query}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )

        try:
            raw = self._llm.invoke(prompt)
            text = getattr(raw, "content", "").strip()
            if not text:
                return self._extractive_fallback_answer(hits)
            if "INSUFFICIENT_DATA" in text.upper():
                return (
                    "I do not have enough evidence in retrieved ERP records to answer safely. "
                    "Please refine the question with a clearer entity or time window."
                )
            return text
        except Exception:
            return self._extractive_fallback_answer(hits)

    def _extractive_fallback_answer(self, hits: list[SearchResult]) -> str:
        top = hits[:3]
        if not top:
            return "No relevant ERP evidence was retrieved."

        summary_lines = ["Based on retrieved ERP records:"]
        for i, h in enumerate(top, start=1):
            ds = str(h.metadata.get("dataset", "unknown"))
            rec = str(h.metadata.get("record_id", ""))
            summary_lines.append(f"{i}. [{ds}:{rec}] {h.content}")
        summary_lines.append("Answer is grounded only in these records.")
        return "\n".join(summary_lines)
