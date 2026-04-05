from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


DATASET_FILES = {
    "sales": "sales.csv",
    "inventory": "inventory.csv",
    "employee_tasks": "employee_tasks.csv",
    "commissions": "commissions.csv",
}

CANONICAL_PRODUCTS = [
    "Hydraulic Pump",
    "Servo Motor",
    "Conveyor Belt",
    "Control Valve",
    "Bearing Set",
    "Gear Assembly",
    "Pressure Sensor",
    "Industrial Filter",
    "PLC Module",
    "Pneumatic Cylinder",
    "Drive Shaft",
    "Cooling Fan",
]

PRODUCT_KEY_TO_CANONICAL = {
    "".join(ch for ch in name.lower() if ch.isalnum()): name for name in CANONICAL_PRODUCTS
}


def _canonicalize_product(value: Any) -> Any:
    if value is None or pd.isna(value):
        return value
    cleaned = "".join(ch for ch in str(value).strip().lower() if ch.isalnum())
    return PRODUCT_KEY_TO_CANONICAL.get(cleaned, str(value).strip())


def _resolve_dataset_path(dataset: str, data_dir: str | Path = "data/mock") -> Path:
    if dataset not in DATASET_FILES:
        raise ValueError(f"Unknown dataset '{dataset}'.")
    path = Path(data_dir) / DATASET_FILES[dataset]
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. Run Step 2 generator first."
        )
    return path


def _apply_pagination(df: pd.DataFrame, limit: int, offset: int) -> pd.DataFrame:
    safe_offset = max(0, int(offset))
    safe_limit = max(1, min(1000, int(limit)))
    return df.iloc[safe_offset : safe_offset + safe_limit]


def _to_response(
    dataset: str,
    original_df: pd.DataFrame,
    transformed_df: pd.DataFrame,
    paged_df: pd.DataFrame,
    applied_filters: dict[str, Any],
) -> dict[str, Any]:
    return {
        "data": paged_df.to_dict(orient="records"),
        "meta": {
            "dataset": dataset,
            "total_rows_in_file": int(len(original_df)),
            "rows_after_filters": int(len(transformed_df)),
            "rows_returned": int(len(paged_df)),
            "applied_filters": applied_filters,
            "normalization": {
                "trimmed_text_fields": True,
                "canonical_product_names": True,
                "coerced_numeric_fields": True,
                "coerced_date_fields": True,
            },
            "data_quality": {
                "missing_values_present": int(original_df.isna().sum().sum()),
                "duplicate_rows_detected": int(original_df.duplicated().sum()),
            },
        },
    }


def get_sales_data(
    start_date: str | None = None,
    end_date: str | None = None,
    product: str | None = None,
    limit: int = 100,
    offset: int = 0,
    data_dir: str | Path = "data/mock",
) -> dict[str, Any]:
    path = _resolve_dataset_path("sales", data_dir)
    df = pd.read_csv(path)
    original_df = df.copy()

    df["product"] = df["product"].apply(_canonicalize_product)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")

    filters: dict[str, Any] = {}
    if start_date:
        start = pd.to_datetime(start_date, errors="coerce")
        df = df[df["date"] >= start]
        filters["start_date"] = start_date
    if end_date:
        end = pd.to_datetime(end_date, errors="coerce")
        df = df[df["date"] <= end]
        filters["end_date"] = end_date
    if product:
        canonical = _canonicalize_product(product)
        df = df[df["product"] == canonical]
        filters["product"] = canonical

    df = df.sort_values("date", ascending=False)
    paged = _apply_pagination(df, limit=limit, offset=offset)
    paged = paged.assign(date=paged["date"].dt.strftime("%Y-%m-%d"))

    return _to_response("sales", original_df, df, paged, filters)


def get_inventory_data(
    product: str | None = None,
    below_reorder_only: bool = False,
    limit: int = 100,
    offset: int = 0,
    data_dir: str | Path = "data/mock",
) -> dict[str, Any]:
    path = _resolve_dataset_path("inventory", data_dir)
    df = pd.read_csv(path)
    original_df = df.copy()

    df["product"] = df["product"].apply(_canonicalize_product)
    df["stock_level"] = pd.to_numeric(df["stock_level"], errors="coerce")
    df["reorder_threshold"] = pd.to_numeric(df["reorder_threshold"], errors="coerce")
    df["last_updated"] = pd.to_datetime(df["last_updated"], errors="coerce")

    filters: dict[str, Any] = {}
    if product:
        canonical = _canonicalize_product(product)
        df = df[df["product"] == canonical]
        filters["product"] = canonical
    if below_reorder_only:
        df = df[df["stock_level"] < df["reorder_threshold"]]
        filters["below_reorder_only"] = True

    df = df.sort_values("last_updated", ascending=False)
    paged = _apply_pagination(df, limit=limit, offset=offset)
    paged = paged.assign(last_updated=paged["last_updated"].dt.strftime("%Y-%m-%d"))

    return _to_response("inventory", original_df, df, paged, filters)


def get_employee_tasks(
    assigned_employee: str | None = None,
    task_status: str | None = None,
    deadline_before: str | None = None,
    limit: int = 100,
    offset: int = 0,
    data_dir: str | Path = "data/mock",
) -> dict[str, Any]:
    path = _resolve_dataset_path("employee_tasks", data_dir)
    df = pd.read_csv(path)
    original_df = df.copy()

    df["assigned_employee"] = df["assigned_employee"].astype("string").str.strip()
    df["task_status"] = df["task_status"].astype("string").str.strip().str.lower()
    df["deadline"] = pd.to_datetime(df["deadline"], errors="coerce")

    filters: dict[str, Any] = {}
    if assigned_employee:
        value = assigned_employee.strip().lower()
        df = df[
            df["assigned_employee"].astype("string").str.lower() == value
        ]
        filters["assigned_employee"] = assigned_employee.strip()
    if task_status:
        value = task_status.strip().lower()
        df = df[df["task_status"] == value]
        filters["task_status"] = value
    if deadline_before:
        bound = pd.to_datetime(deadline_before, errors="coerce")
        df = df[df["deadline"] <= bound]
        filters["deadline_before"] = deadline_before

    df = df.sort_values("deadline", ascending=True)
    paged = _apply_pagination(df, limit=limit, offset=offset)
    paged = paged.assign(deadline=paged["deadline"].dt.strftime("%Y-%m-%d"))

    return _to_response("employee_tasks", original_df, df, paged, filters)


def get_commissions_data(
    employee: str | None = None,
    min_sales_amount: float | None = None,
    period: str | None = None,
    limit: int = 100,
    offset: int = 0,
    data_dir: str | Path = "data/mock",
) -> dict[str, Any]:
    path = _resolve_dataset_path("commissions", data_dir)
    df = pd.read_csv(path)
    original_df = df.copy()

    df["employee"] = df["employee"].astype("string").str.strip()
    df["sales_amount"] = pd.to_numeric(df["sales_amount"], errors="coerce")
    df["commission_earned"] = pd.to_numeric(df["commission_earned"], errors="coerce")
    df["period"] = pd.to_datetime(df["period"], errors="coerce")

    filters: dict[str, Any] = {}
    if employee:
        value = employee.strip().lower()
        df = df[df["employee"].astype("string").str.lower() == value]
        filters["employee"] = employee.strip()
    if min_sales_amount is not None:
        df = df[df["sales_amount"] >= float(min_sales_amount)]
        filters["min_sales_amount"] = float(min_sales_amount)
    if period:
        month = pd.to_datetime(period, errors="coerce")
        if pd.isna(month):
            df = df.iloc[0:0]
        else:
            month_start = month.replace(day=1)
            next_month = (month_start + pd.offsets.MonthBegin(1)).to_pydatetime()
            df = df[(df["period"] >= month_start) & (df["period"] < next_month)]
        filters["period"] = period

    df = df.sort_values("period", ascending=False)
    paged = _apply_pagination(df, limit=limit, offset=offset)
    paged = paged.assign(period=paged["period"].dt.strftime("%Y-%m-%d"))

    return _to_response("commissions", original_df, df, paged, filters)
