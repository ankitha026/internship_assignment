from __future__ import annotations

"""
Structured Query Engine — handles analytical ERP queries directly on clean data.

Covers query types:
  1. Filtering       — by product, employee, date, status
  2. Aggregation     — SUM, COUNT, AVG, MIN, MAX
  3. Grouping        — breakdown by dimension (product, employee)
  4. Ranking         — top/bottom N
  5. Temporal        — last N days, this month, trends
  6. Operational     — out-of-stock, pending tasks, overdue
  7. Comparative     — Product A vs B, this month vs last month
  8. Data Quality    — missing, duplicates
  9. Derived         — commission %, profit-like metrics

Returns a StructuredResult when it can answer directly, or None to signal
the caller should fall back to RAG.
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from app.data.api_layer import CANONICAL_PRODUCTS

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Return type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StructuredResult:
    answer: str
    confidence: str = "high"
    table: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _load(dataset: str, clean_dir: Path) -> pd.DataFrame | None:
    path = clean_dir / f"{dataset}.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.warning("Failed to load %s: %s", dataset, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Date range parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_date_range(query: str) -> tuple[date | None, date | None]:
    """
    Parse natural language date expressions into (start, end) date pair.

    Supported patterns
    ------------------
    - "last N days"              → today-N .. today
    - "last week"                → today-7 .. today
    - "last month"               → first day .. last day of previous month
    - "this month"               → first day of current month .. today
    - "this week"                → Monday this week .. today
    - "last year" / "this year"
    - "recent"                   → last 30 days (alias)
    - "YYYY-MM-DD to YYYY-MM-DD" → explicit range
    - "before YYYY-MM-DD"        → open-ended upper bound
    - "after YYYY-MM-DD"         → open-ended lower bound
    """
    q = query.lower()
    today = date.today()

    # Explicit range
    m = re.search(r"(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})", q)
    if m:
        try:
            return date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2))
        except ValueError:
            pass

    # before / after single date
    m = re.search(r"before\s+(\d{4}-\d{2}-\d{2})", q)
    if m:
        try:
            return None, date.fromisoformat(m.group(1))
        except ValueError:
            pass

    m = re.search(r"after\s+(\d{4}-\d{2}-\d{2})", q)
    if m:
        try:
            return date.fromisoformat(m.group(1)), None
        except ValueError:
            pass

    # "last N days"
    m = re.search(r"last\s+(\d+)\s+days?", q)
    if m:
        n = int(m.group(1))
        return today - timedelta(days=n), today

    if "last week" in q:
        return today - timedelta(days=7), today

    if "this week" in q:
        start_of_week = today - timedelta(days=today.weekday())
        return start_of_week, today

    if "last month" in q:
        first_this = today.replace(day=1)
        last_prev = first_this - timedelta(days=1)
        first_prev = last_prev.replace(day=1)
        return first_prev, last_prev

    if "this month" in q:
        return today.replace(day=1), today

    if "last year" in q or "past year" in q:
        y = today.year - 1
        return date(y, 1, 1), date(y, 12, 31)

    if "this year" in q:
        return date(today.year, 1, 1), today

    # "recent" = last 30 days
    if "recent" in q:
        return today - timedelta(days=30), today

    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Entity extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_product(query: str) -> str | None:
    """Fuzzy product extraction: full match → token-subset → partial-token."""
    tokens = set(re.findall(r"[a-z0-9]+", query.lower()))

    # Full canonical key inside query
    for product in CANONICAL_PRODUCTS:
        key = "".join(ch for ch in product.lower() if ch.isalnum())
        if key in "".join(ch for ch in query.lower() if ch.isalnum()):
            return product

    # All product tokens present in query tokens
    for product in CANONICAL_PRODUCTS:
        p_tokens = set(re.findall(r"[a-z0-9]+", product.lower()))
        if p_tokens and p_tokens.issubset(tokens):
            return product

    # At least one significant token (≥4 chars) matches
    for product in CANONICAL_PRODUCTS:
        for tok in re.findall(r"[a-z0-9]+", product.lower()):
            if len(tok) >= 4 and tok in tokens:
                return product

    return None


def extract_employee(query: str, df: pd.DataFrame) -> str | None:
    """Match employee name from query against known employee values in df."""
    emp_col = "assigned_employee" if "assigned_employee" in df.columns else (
        "employee" if "employee" in df.columns else None
    )
    if emp_col is None:
        return None

    employees = df[emp_col].dropna().unique()
    q_lower = query.lower()

    for emp in employees:
        if str(emp).lower() in q_lower:
            return str(emp)

    # Partial first-name match (≥3 chars)
    for emp in employees:
        first = str(emp).split()[0].lower()
        if len(first) >= 3 and first in q_lower:
            return str(emp)

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Intent classification
# ─────────────────────────────────────────────────────────────────────────────

_OPERATIONAL = {"out of stock", "low stock", "below reorder", "overdue", "unpaid"}
_OPERATIONAL_SINGLE = {"pending", "incomplete"}
_AGGREGATE = {"total", "sum", "count", "how many", "average", "avg", "mean", "minimum", "maximum"}
_AGGREGATE_SINGLE = {"min", "max"}
_RANK = {"top", "highest", "lowest", "best", "worst", "most", "least", "ranking", "bottom"}
_GROUP = {"by product", "per product", "by employee", "per employee", "breakdown", "group by", "grouped by"}
_COMPARE = {" vs ", " versus ", " compared to ", " compare "}
_TEMPORAL = {
    "last week", "last month", "this month", "this week", "last year", "this year",
    "trend", "over time", "daily", "weekly", "monthly", "last 30 days", "last 7 days", "recent",
}
_DATA_QUALITY = {"missing", "duplicate", "duplicates", "data quality", "null", "invalid"}
_DERIVED = {"percent", "rate", "turnover", "conversion", "profit margin"}


def classify_intent(query: str) -> str:
    q = query.lower()

    if any(w in q for w in _OPERATIONAL):
        return "operational"
    if any(w in q for w in _OPERATIONAL_SINGLE):
        # "pending" alone is too broad; only route if task context present
        if any(w in q for w in ["task", "tasks", "employee"]):
            return "operational"

    if any(w in q for w in _COMPARE):
        return "compare"

    if any(w in q for w in _GROUP):
        return "group"

    # Derived: commission rate/percent, inventory turnover etc.
    if any(w in q for w in _DERIVED):
        return "derived"

    if any(w in q for w in _AGGREGATE):
        return "aggregate"
    if any(w in q for w in _AGGREGATE_SINGLE):
        if any(w in q for w in ["sale", "sales", "stock", "commission", "revenue"]):
            return "aggregate"

    if any(w in q for w in _RANK):
        return "rank"

    if any(w in q for w in _TEMPORAL):
        return "temporal"

    if any(w in q for w in _DATA_QUALITY):
        return "data_quality"

    return "general"


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _apply_date_filter(
    df: pd.DataFrame, date_col: str, start: date | None, end: date | None
) -> pd.DataFrame:
    if date_col not in df.columns or (start is None and end is None):
        return df
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if start:
        df = df[df[date_col].dt.date >= start]
    if end:
        df = df[df[date_col].dt.date <= end]
    return df


def _period_label(start: date | None, end: date | None) -> str:
    if start and end:
        return f" from {start} to {end}"
    if start:
        return f" after {start}"
    if end:
        return f" before {end}"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Intent handlers
# ─────────────────────────────────────────────────────────────────────────────

def _handle_operational(query: str, clean_dir: Path) -> StructuredResult | None:
    q = query.lower()

    # ── Out-of-stock / low stock ──────────────────────────────────────────────
    if any(w in q for w in ["out of stock", "low stock", "below reorder"]):
        df = _load("inventory", clean_dir)
        if df is None:
            return None
        df["stock_level"] = pd.to_numeric(df["stock_level"], errors="coerce")
        df["reorder_threshold"] = pd.to_numeric(df["reorder_threshold"], errors="coerce")
        low = df[df["stock_level"] < df["reorder_threshold"]].dropna(
            subset=["stock_level", "reorder_threshold"]
        )
        product = extract_product(query)
        if product:
            low = low[low["product"].str.lower() == product.lower()]

        if low.empty:
            return StructuredResult(
                answer="No products are currently below their reorder threshold.", confidence="high"
            )

        lines = [
            f"  • {row['product']}: stock={int(row['stock_level'])}, threshold={int(row['reorder_threshold'])}"
            for _, row in low.iterrows()
        ]
        return StructuredResult(
            answer=f"{len(low)} item(s) below reorder threshold:\n" + "\n".join(lines),
            confidence="high",
            table=low[["product", "stock_level", "reorder_threshold"]].to_dict(orient="records"),
        )

    # ── Pending / overdue tasks ───────────────────────────────────────────────
    if any(w in q for w in ["pending", "overdue", "incomplete"]):
        df = _load("employee_tasks", clean_dir)
        if df is None:
            return None

        if "overdue" in q:
            df["deadline"] = pd.to_datetime(df["deadline"], errors="coerce")
            today_ts = pd.Timestamp(date.today())
            subset = df[
                (df["task_status"] != "completed") & (df["deadline"] < today_ts)
            ]
            label = "overdue"
        else:
            subset = df[df["task_status"] == "pending"]
            label = "pending"

        employee = extract_employee(query, df)
        if employee:
            subset = subset[
                subset["assigned_employee"].str.lower() == employee.lower()
            ]

        if subset.empty:
            return StructuredResult(
                answer=f"No {label} tasks found{' for ' + employee if employee else ''}.",
                confidence="high",
            )

        lines = [
            f"  • Task {int(row['task_id'])}: {row.get('task_type', 'task')} — "
            f"{row['assigned_employee']}, deadline {row['deadline']}"
            for _, row in subset.head(15).iterrows()
        ]
        answer = f"{len(subset)} {label} task(s):\n" + "\n".join(lines)
        if len(subset) > 15:
            answer += f"\n  ... and {len(subset) - 15} more."
        return StructuredResult(
            answer=answer,
            confidence="high",
            table=subset[["task_id", "assigned_employee", "task_status", "deadline"]]
            .head(20)
            .to_dict(orient="records"),
        )

    # ── Unpaid commissions ────────────────────────────────────────────────────
    if "unpaid" in q or "not paid" in q:
        return StructuredResult(
            answer=(
                "Commission payment status is not tracked in this dataset. "
                "All commission records show earned amounts only."
            ),
            confidence="high",
        )

    return None


def _handle_aggregate(query: str, clean_dir: Path) -> StructuredResult | None:
    q = query.lower()
    product = extract_product(query)
    start, end = parse_date_range(query)
    plabel = _period_label(start, end)

    # ── Sales aggregation ─────────────────────────────────────────────────────
    if any(w in q for w in ["sale", "sales", "revenue", "order"]):
        df = _load("sales", clean_dir)
        if df is None:
            return None
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
        sub = _apply_date_filter(df, "date", start, end)
        if product:
            sub = sub[sub["product"].str.lower() == product.lower()]
        if sub.empty:
            return StructuredResult(
                answer=f"No sales records found{' for ' + product if product else ''}{plabel}.",
                confidence="high",
            )

        plbl = f" for {product}" if product else ""

        if any(w in q for w in ["count", "how many", "number of"]):
            return StructuredResult(answer=f"{len(sub)} sales record(s){plbl}{plabel}.", confidence="high")
        if any(w in q for w in ["average", "avg", "mean"]):
            if "quantity" in q:
                v = sub["quantity"].mean()
                return StructuredResult(answer=f"Average quantity per sale{plbl}{plabel}: {v:.1f} units", confidence="high")
            v = sub["revenue"].mean()
            return StructuredResult(answer=f"Average revenue per sale{plbl}{plabel}: ₹{v:,.2f}", confidence="high")
        if any(w in q for w in ["max", "maximum", "highest"]):
            if "quantity" in q:
                row = sub.loc[sub["quantity"].idxmax()]
                return StructuredResult(
                    answer=f"Highest quantity sale{plbl}: {int(row['quantity'])} units on {row['date']} (sale #{int(row['sale_id'])})",
                    confidence="high",
                )
            row = sub.loc[sub["revenue"].idxmax()]
            return StructuredResult(
                answer=f"Highest revenue sale{plbl}: ₹{row['revenue']:,.2f} on {row['date']} (sale #{int(row['sale_id'])})",
                confidence="high",
            )
        if any(w in q for w in ["min", "minimum", "lowest"]):
            if "quantity" in q:
                row = sub.loc[sub["quantity"].idxmin()]
                return StructuredResult(
                    answer=f"Lowest quantity sale{plbl}: {int(row['quantity'])} units on {row['date']}",
                    confidence="high",
                )
            row = sub.loc[sub["revenue"].idxmin()]
            return StructuredResult(
                answer=f"Lowest revenue sale{plbl}: ₹{row['revenue']:,.2f} on {row['date']}",
                confidence="high",
            )
        if "quantity" in q or "units" in q:
            v = int(sub["quantity"].sum())
            return StructuredResult(answer=f"Total quantity sold{plbl}{plabel}: {v:,} units", confidence="high")
        # Default: revenue total
        total_rev = sub["revenue"].sum()
        total_qty = int(sub["quantity"].sum())
        count = len(sub)
        avg = total_rev / count if count else 0
        return StructuredResult(
            answer=(
                f"Sales summary{plbl}{plabel}:\n"
                f"  Records:          {count}\n"
                f"  Total quantity:   {total_qty:,} units\n"
                f"  Total revenue:    ₹{total_rev:,.2f}\n"
                f"  Average per sale: ₹{avg:,.2f}"
            ),
            confidence="high",
        )

    # ── Commission aggregation ────────────────────────────────────────────────
    if any(w in q for w in ["commission", "earned"]):
        df = _load("commissions", clean_dir)
        if df is None:
            return None
        df["commission_earned"] = pd.to_numeric(df["commission_earned"], errors="coerce")
        df["sales_amount"] = pd.to_numeric(df["sales_amount"], errors="coerce")
        employee = extract_employee(query, df)
        sub = _apply_date_filter(df, "period", start, end)
        if employee:
            sub = sub[sub["employee"].str.lower() == employee.lower()]
        if sub.empty:
            return StructuredResult(answer="No commission records match.", confidence="high")
        eplbl = f" for {employee}" if employee else ""

        if any(w in q for w in ["average", "avg"]):
            v = sub["commission_earned"].mean()
            return StructuredResult(answer=f"Average commission earned{eplbl}: ₹{v:,.2f}", confidence="high")
        if any(w in q for w in ["max", "maximum", "highest"]):
            row = sub.loc[sub["commission_earned"].idxmax()]
            return StructuredResult(
                answer=f"Highest commission: {row['employee']} earned ₹{row['commission_earned']:,.2f} in period {row['period']}",
                confidence="high",
            )
        total = sub["commission_earned"].sum()
        return StructuredResult(
            answer=f"Total commission earned{eplbl}{plabel}: ₹{total:,.2f} ({len(sub)} records)",
            confidence="high",
        )

    # ── Inventory aggregation ─────────────────────────────────────────────────
    if any(w in q for w in ["inventory", "stock"]):
        df = _load("inventory", clean_dir)
        if df is None:
            return None
        df["stock_level"] = pd.to_numeric(df["stock_level"], errors="coerce")
        sub = df.copy()
        if product:
            sub = sub[sub["product"].str.lower() == product.lower()]
        plbl = f" for {product}" if product else ""

        if any(w in q for w in ["average", "avg"]):
            v = sub["stock_level"].mean()
            return StructuredResult(answer=f"Average stock level{plbl}: {v:.1f} units", confidence="high")
        if any(w in q for w in ["count", "how many"]):
            return StructuredResult(answer=f"{len(sub)} inventory record(s){plbl}.", confidence="high")
        v = int(sub["stock_level"].sum())
        return StructuredResult(answer=f"Total stock{plbl}: {v:,} units across {len(sub)} records", confidence="high")

    # ── Task aggregation ──────────────────────────────────────────────────────
    if any(w in q for w in ["task", "tasks"]):
        df = _load("employee_tasks", clean_dir)
        if df is None:
            return None
        employee = extract_employee(query, df)
        sub = df.copy()
        if employee:
            sub = sub[sub["assigned_employee"].str.lower() == employee.lower()]
        eplbl = f" for {employee}" if employee else ""

        if "pending" in q:
            n = int((sub["task_status"] == "pending").sum())
            return StructuredResult(answer=f"{n} pending task(s){eplbl}.", confidence="high")
        if "completed" in q:
            n = int((sub["task_status"] == "completed").sum())
            return StructuredResult(answer=f"{n} completed task(s){eplbl}.", confidence="high")
        return StructuredResult(answer=f"Total {len(sub)} task(s){eplbl}.", confidence="high")

    return None


def _handle_rank(query: str, clean_dir: Path) -> StructuredResult | None:
    q = query.lower()
    m = re.search(r"\b(\d+)\b", q)
    n = max(1, min(int(m.group(1)) if m else 5, 20))
    is_bottom = any(w in q for w in ["bottom", "lowest", "least", "worst", "minimum", "min"])
    ascending = is_bottom
    label = "Bottom" if is_bottom else "Top"
    start, end = parse_date_range(query)

    # ── Products by stock ─────────────────────────────────────────────────────
    if any(w in q for w in ["stock", "inventory"]):
        df = _load("inventory", clean_dir)
        if df is None:
            return None
        df["stock_level"] = pd.to_numeric(df["stock_level"], errors="coerce")
        ranked = (
            df.groupby("product")["stock_level"]
            .max()
            .reset_index()
            .sort_values("stock_level", ascending=ascending)
            .head(n)
        )
        lines = [
            f"  {i+1}. {row['product']}: {int(row['stock_level'])} units"
            for i, (_, row) in enumerate(ranked.iterrows())
        ]
        return StructuredResult(
            answer=f"{label} {n} products by stock level:\n" + "\n".join(lines),
            confidence="high",
            table=ranked.to_dict(orient="records"),
        )

    # ── Products by sales or revenue ──────────────────────────────────────────
    if any(w in q for w in ["product", "item", "selling", "sold", "sale", "sales", "revenue"]):
        df = _load("sales", clean_dir)
        if df is None:
            return None
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        df = _apply_date_filter(df, "date", start, end)

        if "quantity" in q or "units" in q:
            ranked = (
                df.groupby("product")["quantity"]
                .sum()
                .reset_index()
                .rename(columns={"quantity": "total_quantity"})
                .sort_values("total_quantity", ascending=ascending)
                .head(n)
            )
            lines = [
                f"  {i+1}. {row['product']}: {int(row['total_quantity']):,} units"
                for i, (_, row) in enumerate(ranked.iterrows())
            ]
            return StructuredResult(
                answer=f"{label} {n} products by quantity sold:\n" + "\n".join(lines),
                confidence="high",
                table=ranked.to_dict(orient="records"),
            )
        ranked = (
            df.groupby("product")["revenue"]
            .sum()
            .reset_index()
            .rename(columns={"revenue": "total_revenue"})
            .sort_values("total_revenue", ascending=ascending)
            .head(n)
        )
        lines = [
            f"  {i+1}. {row['product']}: ₹{row['total_revenue']:,.2f}"
            for i, (_, row) in enumerate(ranked.iterrows())
        ]
        return StructuredResult(
            answer=f"{label} {n} products by revenue:\n" + "\n".join(lines),
            confidence="high",
            table=ranked.to_dict(orient="records"),
        )

    # ── Employees by commission ───────────────────────────────────────────────
    if any(w in q for w in ["employee", "commission", "earner", "performer"]):
        df = _load("commissions", clean_dir)
        if df is None:
            return None
        df["commission_earned"] = pd.to_numeric(df["commission_earned"], errors="coerce")
        df = _apply_date_filter(df, "period", start, end)
        ranked = (
            df.groupby("employee")["commission_earned"]
            .sum()
            .reset_index()
            .rename(columns={"commission_earned": "total_commission"})
            .sort_values("total_commission", ascending=ascending)
            .head(n)
        )
        lines = [
            f"  {i+1}. {row['employee']}: ₹{row['total_commission']:,.2f}"
            for i, (_, row) in enumerate(ranked.iterrows())
        ]
        return StructuredResult(
            answer=f"{label} {n} employees by commission earned:\n" + "\n".join(lines),
            confidence="high",
            table=ranked.to_dict(orient="records"),
        )

    return None


def _handle_group(query: str, clean_dir: Path) -> StructuredResult | None:
    q = query.lower()
    start, end = parse_date_range(query)
    plabel = _period_label(start, end)

    # classify_intent already guaranteed this is a "group" query.
    # Sub-route purely by which domain noun appears — no phrase enumeration needed.

    # ── Commissions per employee ──────────────────────────────────────────────
    # Check commissions before tasks so "commission per employee" doesn't
    # fall through to the task handler.
    if "commission" in q or "commissions" in q:
        df = _load("commissions", clean_dir)
        if df is None:
            return None
        df["commission_earned"] = pd.to_numeric(df["commission_earned"], errors="coerce")
        df = _apply_date_filter(df, "period", start, end)
        grp = (
            df.groupby("employee")["commission_earned"]
            .sum()
            .reset_index()
            .rename(columns={"commission_earned": "total_commission"})
            .sort_values("total_commission", ascending=False)
        )
        lines = [f"  • {row['employee']}: ₹{row['total_commission']:,.2f}" for _, row in grp.iterrows()]
        return StructuredResult(
            answer=f"Commissions by employee{plabel}:\n" + "\n".join(lines),
            confidence="high",
            table=grp.to_dict(orient="records"),
        )

    # ── Tasks per employee ────────────────────────────────────────────────────
    if "task" in q or "tasks" in q:
        df = _load("employee_tasks", clean_dir)
        if df is None:
            return None
        grp = (
            df.groupby("assigned_employee")["task_id"]
            .count()
            .reset_index()
            .rename(columns={"assigned_employee": "employee", "task_id": "task_count"})
            .sort_values("task_count", ascending=False)
        )
        lines = [f"  • {row['employee']}: {row['task_count']} task(s)" for _, row in grp.iterrows()]
        return StructuredResult(
            answer="Tasks per employee:\n" + "\n".join(lines),
            confidence="high",
            table=grp.to_dict(orient="records"),
        )

    # ── Sales / revenue by product (default) ─────────────────────────────────
    df = _load("sales", clean_dir)
    if df is None:
        return None
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df = _apply_date_filter(df, "date", start, end)
    grp = (
        df.groupby("product")
        .agg(total_revenue=("revenue", "sum"), total_quantity=("quantity", "sum"), orders=("sale_id", "count"))
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )
    lines = [
        f"  • {row['product']}: ₹{row['total_revenue']:,.2f} | {int(row['total_quantity']):,} units | {row['orders']} orders"
        for _, row in grp.iterrows()
    ]
    return StructuredResult(
        answer=f"Sales breakdown by product{plabel}:\n" + "\n".join(lines),
        confidence="high",
        table=grp.to_dict(orient="records"),
    )


def _handle_temporal(query: str, clean_dir: Path) -> StructuredResult | None:
    q = query.lower()
    start, end = parse_date_range(query)
    product = extract_product(query)

    if start is None and end is None:
        # Default: last 90 days
        start = date.today() - timedelta(days=90)
        end = date.today()
    plabel = _period_label(start, end)

    if any(w in q for w in ["sale", "sales", "revenue"]):
        df = _load("sales", clean_dir)
        if df is None:
            return None
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        df = _apply_date_filter(df, "date", start, end)
        if product:
            df = df[df["product"].str.lower() == product.lower()]
        if df.empty:
            plbl = f" for {product}" if product else ""
            return StructuredResult(
                answer=f"No sales records found{plbl}{plabel}.", confidence="high"
            )

        # Granularity
        if "weekly" in q or "week" in q:
            df["period"] = pd.to_datetime(df["date"]).dt.to_period("W").astype(str)
            gran = "Weekly"
        elif "daily" in q or "day" in q:
            df["period"] = pd.to_datetime(df["date"]).dt.date.astype(str)
            gran = "Daily"
        else:
            df["period"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
            gran = "Monthly"

        grp = (
            df.groupby("period")
            .agg(total_revenue=("revenue", "sum"), total_qty=("quantity", "sum"), orders=("sale_id", "count"))
            .reset_index()
        )
        lines = [
            f"  {row['period']}: ₹{row['total_revenue']:,.2f} | {int(row['total_qty']):,} units | {row['orders']} orders"
            for _, row in grp.iterrows()
        ]
        plbl = f" for {product}" if product else ""
        return StructuredResult(
            answer=f"{gran} sales trend{plbl}{plabel}:\n" + "\n".join(lines),
            confidence="high",
            table=grp.to_dict(orient="records"),
        )

    return None


def _handle_compare(query: str, clean_dir: Path) -> StructuredResult | None:
    q = query.lower()

    # ── Compare two products ──────────────────────────────────────────────────
    matched = [
        p for p in CANONICAL_PRODUCTS
        if "".join(ch for ch in p.lower() if ch.isalnum())
        in "".join(ch for ch in q if ch.isalnum())
    ]
    if len(matched) >= 2:
        df = _load("sales", clean_dir)
        if df is None:
            return None
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        start, end = parse_date_range(query)
        df = _apply_date_filter(df, "date", start, end)
        plabel = _period_label(start, end)

        lines = []
        for p in matched[:3]:
            sub = df[df["product"].str.lower() == p.lower()]
            total_rev = sub["revenue"].sum()
            total_qty = int(sub["quantity"].sum())
            lines.append(
                f"  • {p}: ₹{total_rev:,.2f} revenue | {total_qty:,} units | {len(sub)} orders"
            )
        return StructuredResult(
            answer=f"Product comparison{plabel}:\n" + "\n".join(lines), confidence="high"
        )

    # ── This month vs last month ──────────────────────────────────────────────
    if "this month" in q and "last month" in q:
        df = _load("sales", clean_dir)
        if df is None:
            return None
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
        today = date.today()
        this_start = today.replace(day=1)
        last_end = this_start - timedelta(days=1)
        last_start = last_end.replace(day=1)
        this = _apply_date_filter(df, "date", this_start, today)
        last = _apply_date_filter(df, "date", last_start, last_end)
        rev_this = this["revenue"].sum()
        rev_last = last["revenue"].sum()
        diff = rev_this - rev_last
        pct = (diff / rev_last * 100) if rev_last > 0 else 0
        trend = "up" if diff > 0 else "down"
        return StructuredResult(
            answer=(
                f"Sales comparison — this month vs last month:\n"
                f"  This month ({this_start} → {today}): ₹{rev_this:,.2f} ({len(this)} orders)\n"
                f"  Last month ({last_start} → {last_end}): ₹{rev_last:,.2f} ({len(last)} orders)\n"
                f"  Change: {trend} ₹{abs(diff):,.2f} ({pct:+.1f}%)"
            ),
            confidence="high",
        )

    return None


def _handle_data_quality(query: str, clean_dir: Path) -> StructuredResult | None:
    q = query.lower()
    datasets: list[str] = []
    if "sale" in q:
        datasets.append("sales")
    if "inventory" in q or "stock" in q:
        datasets.append("inventory")
    if "task" in q:
        datasets.append("employee_tasks")
    if "commission" in q:
        datasets.append("commissions")
    if not datasets:
        datasets = ["sales", "inventory", "employee_tasks", "commissions"]

    lines = []
    for ds in datasets:
        df = _load(ds, clean_dir)
        if df is None:
            continue
        missing = int(df.isna().sum().sum())
        dupes = int(
            (df["is_duplicate"] == True).sum()  # noqa: E712
            if "is_duplicate" in df.columns
            else 0
        )
        had_missing = int(
            (df["had_missing"] == True).sum()  # noqa: E712
            if "had_missing" in df.columns
            else 0
        )
        lines.append(
            f"  • {ds}: {len(df)} rows | {missing} null cells | "
            f"{dupes} marked duplicate | {had_missing} rows had original missing data"
        )

    return StructuredResult(answer="Data quality summary:\n" + "\n".join(lines), confidence="high")


def _handle_filter(query: str, clean_dir: Path) -> StructuredResult | None:
    """Retrieve specific filtered records when explicit filters are present."""
    q = query.lower()
    start, end = parse_date_range(query)
    product = extract_product(query)
    plabel = _period_label(start, end)

    # ── Sales filter ──────────────────────────────────────────────────────────
    if any(w in q for w in ["sale", "sales"]) and (product or start or end):
        df = _load("sales", clean_dir)
        if df is None:
            return None
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        sub = _apply_date_filter(df, "date", start, end)
        if product:
            sub = sub[sub["product"].str.lower() == product.lower()]
        if sub.empty:
            return StructuredResult(
                answer=f"No sales records found{' for ' + product if product else ''}{plabel}.",
                confidence="high",
            )
        lines = [
            f"  Sale #{int(row['sale_id'])}: {row['date']} | {row['product']} | "
            f"{int(row['quantity'])} units | ₹{row['revenue']:,.2f}"
            for _, row in sub.head(10).iterrows()
        ]
        answer = f"{len(sub)} sales record(s){' for ' + product if product else ''}{plabel}:\n" + "\n".join(lines)
        if len(sub) > 10:
            answer += f"\n  ... showing first 10 of {len(sub)}"
        return StructuredResult(answer=answer, confidence="high")

    # ── Task filter ───────────────────────────────────────────────────────────
    if "task" in q:
        df = _load("employee_tasks", clean_dir)
        if df is None:
            return None
        employee = extract_employee(query, df)
        sub = df.copy()
        if employee:
            sub = sub[sub["assigned_employee"].str.lower() == employee.lower()]
        if "pending" in q:
            sub = sub[sub["task_status"] == "pending"]
        elif "completed" in q:
            sub = sub[sub["task_status"] == "completed"]
        elif "in progress" in q or "in_progress" in q:
            sub = sub[sub["task_status"] == "in_progress"]
        sub = _apply_date_filter(sub, "deadline", start, end)

        if sub.empty:
            return StructuredResult(answer="No tasks match the given filters.", confidence="high")

        lines = [
            f"  Task #{int(row['task_id'])}: {row.get('task_type', 'task')} | "
            f"{row['assigned_employee']} | {row['task_status']} | deadline: {row['deadline']}"
            for _, row in sub.head(10).iterrows()
        ]
        answer = f"{len(sub)} task(s):\n" + "\n".join(lines)
        if len(sub) > 10:
            answer += f"\n  ... showing first 10 of {len(sub)}"
        return StructuredResult(answer=answer, confidence="high")

    # ── Commission filter ─────────────────────────────────────────────────────
    if "commission" in q:
        df = _load("commissions", clean_dir)
        if df is None:
            return None
        employee = extract_employee(query, df)
        sub = df.copy()
        if employee:
            sub = sub[sub["employee"].str.lower() == employee.lower()]
        sub = _apply_date_filter(sub, "period", start, end)
        if sub.empty:
            return StructuredResult(answer="No commission records match.", confidence="high")
        sub["commission_earned"] = pd.to_numeric(sub["commission_earned"], errors="coerce")
        lines = [
            f"  #{int(row['commission_id'])}: {row['employee']} | period {row['period']} | earned ₹{row['commission_earned']:,.2f}"
            for _, row in sub.head(10).iterrows()
        ]
        answer = f"{len(sub)} commission record(s):\n" + "\n".join(lines)
        return StructuredResult(answer=answer, confidence="high")

    return None


def _handle_derived(query: str, clean_dir: Path) -> StructuredResult | None:
    """Computed/derived metrics: commission %, inventory turnover."""
    q = query.lower()

    # Commission percentage
    if "commission" in q and ("percent" in q or "rate" in q or "%" in q):
        df = _load("commissions", clean_dir)
        if df is None:
            return None
        df["commission_earned"] = pd.to_numeric(df["commission_earned"], errors="coerce")
        df["sales_amount"] = pd.to_numeric(df["sales_amount"], errors="coerce")
        df = df.dropna(subset=["commission_earned", "sales_amount"])
        df = df[df["sales_amount"] > 0]
        df["rate_pct"] = df["commission_earned"] / df["sales_amount"] * 100
        employee = extract_employee(query, df)
        if employee:
            sub = df[df["employee"].str.lower() == employee.lower()]
            avg = sub["rate_pct"].mean()
            return StructuredResult(
                answer=f"Average commission rate for {employee}: {avg:.2f}%", confidence="high"
            )
        summary = (
            df.groupby("employee")["rate_pct"]
            .mean()
            .reset_index()
            .rename(columns={"rate_pct": "avg_rate_pct"})
            .sort_values("avg_rate_pct", ascending=False)
        )
        lines = [f"  • {row['employee']}: {row['avg_rate_pct']:.2f}%" for _, row in summary.iterrows()]
        return StructuredResult(
            answer="Commission rates by employee:\n" + "\n".join(lines), confidence="high"
        )

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

_HANDLERS = {
    "operational": _handle_operational,
    "aggregate": _handle_aggregate,
    "rank": _handle_rank,
    "group": _handle_group,
    "temporal": _handle_temporal,
    "compare": _handle_compare,
    "data_quality": _handle_data_quality,
    "filter": _handle_filter,
    "derived": _handle_derived,
}


class QueryEngine:
    """
    Routes analytical ERP queries to structured pandas-based handlers.

    Returns a StructuredResult for queries it can answer directly.
    Returns None for general/descriptive queries — caller should use RAG.
    """

    def __init__(self, clean_dir: str = "data/clean") -> None:
        self._clean_dir = Path(clean_dir)

    def try_answer(self, query: str) -> StructuredResult | None:
        intent = classify_intent(query)
        if intent == "general":
            return None

        handler = _HANDLERS.get(intent)
        if handler is None:
            return None

        try:
            result = handler(query, self._clean_dir)
            # Secondary fallback: rank / temporal failed → try filter
            if result is None and intent in ("aggregate", "rank", "temporal"):
                result = _handle_filter(query, self._clean_dir)
            # Check derived metrics as additional pass
            if result is None:
                result = _handle_derived(query, self._clean_dir)
            return result
        except Exception as exc:
            logger.warning("QueryEngine handler %s failed: %s", intent, exc)
            return None
