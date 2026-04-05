from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings


@dataclass
class GenerationSummary:
    dataset: str
    rows: int
    null_values_injected: int
    duplicate_rows_injected: int
    inconsistent_names_injected: int
    spike_or_drop_rows: int


def _clamp_record_count(record_count: int) -> int:
    return max(200, min(500, record_count))


def _build_products() -> list[str]:
    return [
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


def _build_product_variants(products: list[str]) -> dict[str, list[str]]:
    return {
        product: [
            product,
            product.lower(),
            product.replace(" ", "-"),
            product.replace(" ", ""),
            f"{product} ",
        ]
        for product in products
    }


def _build_employees() -> list[str]:
    first_names = [
        "Aarav",
        "Diya",
        "Rohan",
        "Isha",
        "Neel",
        "Kiran",
        "Meera",
        "Vikram",
        "Anaya",
        "Kabir",
        "Priya",
        "Sanjay",
        "Nisha",
        "Rahul",
        "Anil",
        "Sneha",
        "Arjun",
        "Pooja",
        "Manav",
        "Ritu",
    ]
    return [f"{name} K" for name in first_names]


def _inject_duplicates(df: pd.DataFrame, rng: np.random.Generator, duplicate_fraction: float = 0.03) -> tuple[pd.DataFrame, int]:
    dup_count = max(1, int(len(df) * duplicate_fraction))
    source_indices = rng.choice(df.index.to_numpy(), size=dup_count, replace=False)
    target_indices = rng.choice(df.index.to_numpy(), size=dup_count, replace=False)
    df.loc[target_indices] = df.loc[source_indices].to_numpy()
    return df, dup_count


def _inject_nulls(df: pd.DataFrame, rng: np.random.Generator, candidate_columns: list[str], null_fraction: float = 0.02) -> tuple[pd.DataFrame, int]:
    null_count = max(1, int(len(df) * null_fraction))
    for _ in range(null_count):
        row_idx = int(rng.integers(0, len(df)))
        col = candidate_columns[int(rng.integers(0, len(candidate_columns)))]
        df.at[row_idx, col] = None
    return df, null_count


def _inject_inconsistent_names(
    df: pd.DataFrame,
    rng: np.random.Generator,
    product_col: str,
    variants: dict[str, list[str]],
    inconsistency_fraction: float = 0.05,
) -> tuple[pd.DataFrame, int]:
    inconsistent_count = max(1, int(len(df) * inconsistency_fraction))
    indices = rng.choice(df.index.to_numpy(), size=inconsistent_count, replace=False)
    for idx in indices:
        canonical = str(df.at[idx, product_col]).strip()
        if canonical in variants:
            v_list = variants[canonical]
            df.at[idx, product_col] = v_list[int(rng.integers(0, len(v_list)))]
    return df, inconsistent_count


def _generate_sales(record_count: int, rng: np.random.Generator) -> tuple[pd.DataFrame, int]:
    products = _build_products()
    base_prices = {
        "Hydraulic Pump": 780.0,
        "Servo Motor": 620.0,
        "Conveyor Belt": 410.0,
        "Control Valve": 290.0,
        "Bearing Set": 120.0,
        "Gear Assembly": 350.0,
        "Pressure Sensor": 150.0,
        "Industrial Filter": 95.0,
        "PLC Module": 890.0,
        "Pneumatic Cylinder": 270.0,
        "Drive Shaft": 330.0,
        "Cooling Fan": 80.0,
    }
    today = datetime.now().date()
    rows: list[dict[str, Any]] = []
    spike_or_drop_rows = 0

    for i in range(record_count):
        product = products[int(rng.integers(0, len(products)))]
        days_back = int(rng.integers(0, 120))
        sale_date = today - timedelta(days=days_back)

        weekly_factor = 1.15 if sale_date.weekday() in (0, 1, 2) else 0.9
        trend_factor = 1.0 + ((120 - days_back) / 500.0)
        qty = max(1, int(round(rng.normal(20, 6) * weekly_factor * trend_factor)))

        # Controlled anomaly for sudden spike/drop in demand.
        if rng.random() < 0.06:
            qty = max(1, int(round(qty * float(rng.choice([0.3, 2.4])))))
            spike_or_drop_rows += 1

        unit_price = base_prices[product] * float(rng.uniform(0.92, 1.08))
        revenue = round(unit_price * qty, 2)

        rows.append(
            {
                "sale_id": i + 1,
                "date": sale_date.isoformat(),
                "product": product,
                "quantity": qty,
                "revenue": revenue,
            }
        )

    df = pd.DataFrame(rows)
    return df, spike_or_drop_rows


def _generate_inventory(record_count: int, rng: np.random.Generator) -> pd.DataFrame:
    products = _build_products()
    rows: list[dict[str, Any]] = []
    for i in range(record_count):
        product = products[int(rng.integers(0, len(products)))]
        reorder_threshold = int(rng.integers(25, 90))
        stock = int(max(0, rng.normal(120, 35)))
        rows.append(
            {
                "inventory_id": i + 1,
                "product": product,
                "stock_level": stock,
                "reorder_threshold": reorder_threshold,
                "last_updated": (
                    datetime.now().date() - timedelta(days=int(rng.integers(0, 14)))
                ).isoformat(),
            }
        )
    return pd.DataFrame(rows)


def _generate_employee_tasks(record_count: int, rng: np.random.Generator) -> pd.DataFrame:
    employees = _build_employees()
    statuses = ["pending", "in_progress", "completed", "blocked"]
    rows: list[dict[str, Any]] = []

    for i in range(record_count):
        created = datetime.now().date() - timedelta(days=int(rng.integers(0, 60)))
        due = created + timedelta(days=int(rng.integers(1, 12)))
        status = str(rng.choice(statuses, p=[0.25, 0.35, 0.3, 0.1]))
        rows.append(
            {
                "task_id": i + 1,
                "assigned_employee": employees[int(rng.integers(0, len(employees)))],
                "task_status": status,
                "deadline": due.isoformat(),
                "task_type": str(rng.choice(["maintenance", "quality_check", "dispatch", "audit"])),
            }
        )

    return pd.DataFrame(rows)


def _generate_commissions(record_count: int, rng: np.random.Generator) -> pd.DataFrame:
    employees = _build_employees()
    rows: list[dict[str, Any]] = []

    for i in range(record_count):
        sales_amount = round(float(max(2500, rng.normal(12000, 4200))), 2)
        rate = float(rng.choice([0.02, 0.03, 0.04, 0.05, 0.06]))
        rows.append(
            {
                "commission_id": i + 1,
                "employee": employees[int(rng.integers(0, len(employees)))],
                "sales_amount": sales_amount,
                "commission_earned": round(sales_amount * rate, 2),
                "period": (
                    datetime.now().date() - timedelta(days=int(rng.integers(0, 180)))
                ).replace(day=1).isoformat(),
            }
        )

    return pd.DataFrame(rows)


def _apply_common_edge_cases(
    dataset_name: str,
    df: pd.DataFrame,
    rng: np.random.Generator,
    product_variants: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, GenerationSummary]:
    null_columns = {
        "sales": ["revenue", "quantity"],
        "inventory": ["stock_level", "reorder_threshold"],
        "employee_tasks": ["task_status", "assigned_employee"],
        "commissions": ["sales_amount", "commission_earned"],
    }[dataset_name]

    df, null_count = _inject_nulls(df, rng, null_columns, null_fraction=0.02)
    df, duplicate_count = _inject_duplicates(df, rng, duplicate_fraction=0.03)

    inconsistent_names = 0
    if product_variants is not None and "product" in df.columns:
        df, inconsistent_names = _inject_inconsistent_names(
            df,
            rng,
            "product",
            product_variants,
            inconsistency_fraction=0.05,
        )

    summary = GenerationSummary(
        dataset=dataset_name,
        rows=len(df),
        null_values_injected=null_count,
        duplicate_rows_injected=duplicate_count,
        inconsistent_names_injected=inconsistent_names,
        spike_or_drop_rows=0,
    )
    return df, summary


def generate_all_datasets(record_count: int | None = None, output_dir: str | Path = "data/mock") -> dict[str, GenerationSummary]:
    count = _clamp_record_count(record_count or settings.data_records_per_category)
    rng = np.random.default_rng(settings.seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    products = _build_products()
    variants = _build_product_variants(products)

    sales_df, spike_rows = _generate_sales(count, rng)
    sales_df, sales_summary = _apply_common_edge_cases("sales", sales_df, rng, product_variants=variants)
    sales_summary.spike_or_drop_rows = spike_rows

    inventory_df = _generate_inventory(count, rng)
    inventory_df, inventory_summary = _apply_common_edge_cases("inventory", inventory_df, rng, product_variants=variants)

    tasks_df = _generate_employee_tasks(count, rng)
    tasks_df, tasks_summary = _apply_common_edge_cases("employee_tasks", tasks_df, rng)

    commissions_df = _generate_commissions(count, rng)
    commissions_df, commissions_summary = _apply_common_edge_cases("commissions", commissions_df, rng)

    sales_df.to_csv(output_path / "sales.csv", index=False)
    inventory_df.to_csv(output_path / "inventory.csv", index=False)
    tasks_df.to_csv(output_path / "employee_tasks.csv", index=False)
    commissions_df.to_csv(output_path / "commissions.csv", index=False)

    return {
        "sales": sales_summary,
        "inventory": inventory_summary,
        "employee_tasks": tasks_summary,
        "commissions": commissions_summary,
    }


def _print_summary(summary: dict[str, GenerationSummary], output_dir: Path) -> None:
    print(f"CSV output directory: {output_dir.resolve()}")
    for name, stats in summary.items():
        print(
            f"{name}: rows={stats.rows}, nulls={stats.null_values_injected}, "
            f"duplicates={stats.duplicate_rows_injected}, "
            f"inconsistent_names={stats.inconsistent_names_injected}, "
            f"spike_or_drop_rows={stats.spike_or_drop_rows}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate mock ERP datasets and persist them as CSV files."
    )
    parser.add_argument(
        "--records",
        type=int,
        default=settings.data_records_per_category,
        help="Records per category (clamped to 200-500).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/mock",
        help="Directory where CSV files will be written.",
    )
    args = parser.parse_args()

    summary = generate_all_datasets(record_count=args.records, output_dir=args.output_dir)
    _print_summary(summary, Path(args.output_dir))


if __name__ == "__main__":
    main()
