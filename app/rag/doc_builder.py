from __future__ import annotations

"""
Step 6 — Structured ERP records → retrieval documents.

Each cleaned CSV row becomes one LangChain-compatible Document with:
  - page_content : human-readable sentence describing the record
  - metadata     : stable fields for citation, filtering, and provenance

This module reads from data/clean/ (Step 4 outputs) and returns a list of
Documents ready to be embedded and indexed in Step 7.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class ERPDocument:
    """
    Lightweight stand-in for langchain_core.documents.Document.
    Compatible dict structure so Step 7 can pass it directly to FAISS helpers.
    """
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text templates — one sentence per dataset type
# ---------------------------------------------------------------------------

def _sales_text(row: pd.Series) -> str:
    qty = "unknown quantity" if pd.isna(row["quantity"]) else f"{int(row['quantity'])} units"
    rev = "unknown revenue" if pd.isna(row["revenue"]) else f"₹{row['revenue']:,.2f}"
    notes: list[str] = []
    if str(row.get("had_missing", "")).strip().lower() == "true":
        notes.append("had missing fields")
    if str(row.get("is_duplicate", "")).strip().lower() == "true":
        notes.append("was a duplicate")
    note_str = f" [Note: {'; '.join(notes)}]" if notes else ""
    return (
        f"Sales record {int(row['sale_id'])}: On {row['date']}, "
        f"{row['product']} was sold — {qty} for {rev}.{note_str}"
    )


def _inventory_text(row: pd.Series) -> str:
    stock = "unknown" if pd.isna(row["stock_level"]) else int(row["stock_level"])
    threshold = "unknown" if pd.isna(row["reorder_threshold"]) else int(row["reorder_threshold"])
    below = (
        isinstance(stock, int)
        and isinstance(threshold, int)
        and stock < threshold
    )
    alert = " [BELOW REORDER THRESHOLD]" if below else ""
    return (
        f"Inventory record {int(row['inventory_id'])}: {row['product']} — "
        f"stock level {stock}, reorder threshold {threshold}, "
        f"last updated {row['last_updated']}.{alert}"
    )


def _task_text(row: pd.Series) -> str:
    employee = row["assigned_employee"] if pd.notna(row["assigned_employee"]) else "unassigned"
    status = row["task_status"] if pd.notna(row["task_status"]) else "unknown"
    task_type = row["task_type"] if pd.notna(row.get("task_type")) else "general"
    return (
        f"Task {int(row['task_id'])}: {task_type} task assigned to {employee} — "
        f"status is {status}, deadline {row['deadline']}."
    )


def _commission_text(row: pd.Series) -> str:
    sales = "unknown" if pd.isna(row["sales_amount"]) else f"₹{row['sales_amount']:,.2f}"
    earned = "unknown" if pd.isna(row["commission_earned"]) else f"₹{row['commission_earned']:,.2f}"
    return (
        f"Commission record {int(row['commission_id'])}: {row['employee']} — "
        f"sales amount {sales}, commission earned {earned}, period {row['period']}."
    )


# ---------------------------------------------------------------------------
# Per-dataset builders
# ---------------------------------------------------------------------------

def _base_provenance(row: pd.Series) -> dict[str, Any]:
    """Extract provenance flags that every document carries."""
    raw_renamed = row.get("renamed_from", "")
    renamed_val = (
        None
        if pd.isna(raw_renamed) or str(raw_renamed).strip().lower() in ("", "nan")
        else str(raw_renamed).strip()
    )
    return {
        "had_missing": str(row.get("had_missing", "False")).strip().lower() == "true",
        "is_duplicate": str(row.get("is_duplicate", "False")).strip().lower() == "true",
        "renamed_from": renamed_val,
    }


def _build_sales_docs(df: pd.DataFrame) -> list[ERPDocument]:
    docs: list[ERPDocument] = []
    for _, row in df.iterrows():
        docs.append(ERPDocument(
            page_content=_sales_text(row),
            metadata={
                "dataset": "sales",
                "record_id": str(int(row["sale_id"])),
                "date": str(row["date"]),
                "product": str(row["product"]),
                **_base_provenance(row),
            },
        ))
    return docs


def _build_inventory_docs(df: pd.DataFrame) -> list[ERPDocument]:
    docs: list[ERPDocument] = []
    for _, row in df.iterrows():
        stock = row["stock_level"]
        threshold = row["reorder_threshold"]
        below_reorder = (
            pd.notna(stock) and pd.notna(threshold) and float(stock) < float(threshold)
        )
        docs.append(ERPDocument(
            page_content=_inventory_text(row),
            metadata={
                "dataset": "inventory",
                "record_id": str(int(row["inventory_id"])),
                "product": str(row["product"]),
                "stock_level": float(stock) if pd.notna(stock) else None,
                "reorder_threshold": float(threshold) if pd.notna(threshold) else None,
                "below_reorder": below_reorder,
                "last_updated": str(row["last_updated"]),
                **_base_provenance(row),
            },
        ))
    return docs


def _build_task_docs(df: pd.DataFrame) -> list[ERPDocument]:
    docs: list[ERPDocument] = []
    for _, row in df.iterrows():
        docs.append(ERPDocument(
            page_content=_task_text(row),
            metadata={
                "dataset": "employee_tasks",
                "record_id": str(int(row["task_id"])),
                "assigned_employee": str(row["assigned_employee"]) if pd.notna(row["assigned_employee"]) else None,
                "task_status": str(row["task_status"]) if pd.notna(row["task_status"]) else None,
                "deadline": str(row["deadline"]),
                "task_type": str(row.get("task_type", "")) or None,
                **_base_provenance(row),
            },
        ))
    return docs


def _build_commission_docs(df: pd.DataFrame) -> list[ERPDocument]:
    docs: list[ERPDocument] = []
    for _, row in df.iterrows():
        docs.append(ERPDocument(
            page_content=_commission_text(row),
            metadata={
                "dataset": "commissions",
                "record_id": str(int(row["commission_id"])),
                "employee": str(row["employee"]) if pd.notna(row["employee"]) else None,
                "sales_amount": float(row["sales_amount"]) if pd.notna(row["sales_amount"]) else None,
                "commission_earned": float(row["commission_earned"]) if pd.notna(row["commission_earned"]) else None,
                "period": str(row["period"]),
                **_base_provenance(row),
            },
        ))
    return docs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_erp_documents(
    clean_dir: str | Path = "data/clean",
    datasets: list[str] | None = None,
) -> list[ERPDocument]:
    """
    Load all (or selected) cleaned ERP datasets and return a flat list of
    ERPDocuments ready for embedding.

    Parameters
    ----------
    clean_dir:
        Directory containing Step 4 cleaned CSV files.
    datasets:
        Subset of ['sales', 'inventory', 'employee_tasks', 'commissions'].
        Defaults to all four.

    Returns
    -------
    Flat list of ERPDocument objects, one per source record.
    """
    base = Path(clean_dir)
    all_datasets = datasets or ["sales", "inventory", "employee_tasks", "commissions"]
    documents: list[ERPDocument] = []

    builders = {
        "sales": ("sales.csv", _build_sales_docs),
        "inventory": ("inventory.csv", _build_inventory_docs),
        "employee_tasks": ("employee_tasks.csv", _build_task_docs),
        "commissions": ("commissions.csv", _build_commission_docs),
    }

    for name in all_datasets:
        file_name, builder_fn = builders[name]
        path = base / file_name
        if not path.exists():
            raise FileNotFoundError(
                f"Cleaned dataset not found: {path}. Run Step 4 first."
            )
        df = pd.read_csv(path)
        batch = builder_fn(df)
        documents.extend(batch)

    return documents


def corpus_stats(documents: list[ERPDocument]) -> dict[str, Any]:
    """Return a summary of the document corpus for validation."""
    from collections import Counter
    dataset_counts: Counter[str] = Counter(d.metadata["dataset"] for d in documents)
    flagged_missing = sum(1 for d in documents if d.metadata.get("had_missing"))
    flagged_duplicate = sum(1 for d in documents if d.metadata.get("is_duplicate"))
    renamed = sum(1 for d in documents if d.metadata.get("renamed_from"))
    return {
        "total_documents": len(documents),
        "by_dataset": dict(dataset_counts),
        "flagged_had_missing": flagged_missing,
        "flagged_is_duplicate": flagged_duplicate,
        "flagged_renamed_from": renamed,
        "sample_content": documents[0].page_content if documents else "",
        "sample_metadata": documents[0].metadata if documents else {},
    }
