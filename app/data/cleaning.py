from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app.data.api_layer import PRODUCT_KEY_TO_CANONICAL


DATASET_FILES = {
    "sales": "sales.csv",
    "inventory": "inventory.csv",
    "employee_tasks": "employee_tasks.csv",
    "commissions": "commissions.csv",
}


@dataclass
class DatasetQualityReport:
    dataset: str
    before_rows: int
    after_rows: int
    duplicates_before: int
    duplicates_removed: int
    missing_values_before: int
    missing_values_after: int
    product_names_canonicalized: int
    rows_had_missing: int


def _canonicalize_product(value: Any) -> tuple[Any, str]:
    if value is None or pd.isna(value):
        return value, ""

    original = str(value)
    cleaned = "".join(ch for ch in original.strip().lower() if ch.isalnum())
    canonical = PRODUCT_KEY_TO_CANONICAL.get(cleaned, original.strip())

    if canonical != original:
        return canonical, original
    return canonical, ""


def _load_dataset(dataset: str, input_dir: Path) -> pd.DataFrame:
    file_name = DATASET_FILES[dataset]
    path = input_dir / file_name
    if not path.exists():
        raise FileNotFoundError(f"Missing source dataset: {path}")
    return pd.read_csv(path)


def _prepare_provenance(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["had_missing"] = df.isna().any(axis=1)
    df["is_duplicate"] = False
    if "product" in df.columns:
        df["renamed_from"] = ""
    else:
        df["renamed_from"] = ""
    return df


def _apply_canonicalization(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if "product" not in df.columns:
        return df, 0

    renamed_count = 0
    canonical_values: list[Any] = []
    renamed_from_values: list[str] = []

    for value in df["product"].tolist():
        canonical, renamed_from = _canonicalize_product(value)
        canonical_values.append(canonical)
        renamed_from_values.append(renamed_from)
        if renamed_from:
            renamed_count += 1

    df = df.copy()
    df["product"] = canonical_values
    df["renamed_from"] = renamed_from_values
    return df, renamed_count


def _impute_missing_values(dataset: str, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if dataset == "sales":
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
        df["quantity"] = df["quantity"].fillna(df["quantity"].median())
        df["revenue"] = df["revenue"].fillna(df["revenue"].median())
    elif dataset == "inventory":
        df["stock_level"] = pd.to_numeric(df["stock_level"], errors="coerce")
        df["reorder_threshold"] = pd.to_numeric(df["reorder_threshold"], errors="coerce")
        df["stock_level"] = df["stock_level"].fillna(df["stock_level"].median())
        df["reorder_threshold"] = df["reorder_threshold"].fillna(
            df["reorder_threshold"].median()
        )
    elif dataset == "employee_tasks":
        df["task_status"] = df["task_status"].fillna("unknown")
        df["assigned_employee"] = df["assigned_employee"].fillna("unassigned")
    elif dataset == "commissions":
        df["sales_amount"] = pd.to_numeric(df["sales_amount"], errors="coerce")
        df["commission_earned"] = pd.to_numeric(df["commission_earned"], errors="coerce")
        df["sales_amount"] = df["sales_amount"].fillna(df["sales_amount"].median())
        df["commission_earned"] = df["commission_earned"].fillna(
            df["commission_earned"].median()
        )

    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].astype("string").str.strip()

    return df


def _deduplicate(dataset: str, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    dedupe_keys = {
        "sales": ["date", "product", "quantity", "revenue"],
        "inventory": ["product", "stock_level", "reorder_threshold", "last_updated"],
        "employee_tasks": ["assigned_employee", "task_status", "deadline", "task_type"],
        "commissions": ["employee", "sales_amount", "commission_earned", "period"],
    }[dataset]

    dedupe_keys = [k for k in dedupe_keys if k in df.columns]
    duplicate_flags = df.duplicated(subset=dedupe_keys, keep="first")
    duplicate_count = int(duplicate_flags.sum())

    if duplicate_count:
        first_indices = df[df.duplicated(subset=dedupe_keys, keep=False)].index
        df.loc[first_indices, "is_duplicate"] = True

    cleaned = df.drop_duplicates(subset=dedupe_keys, keep="first").copy()
    return cleaned, duplicate_count


def _clean_single_dataset(dataset: str, source_df: pd.DataFrame) -> tuple[pd.DataFrame, DatasetQualityReport]:
    before_rows = int(len(source_df))
    duplicates_before = int(source_df.duplicated().sum())
    missing_before = int(source_df.isna().sum().sum())

    df = _prepare_provenance(source_df)
    df, canonicalized_count = _apply_canonicalization(df)
    rows_had_missing = int(df["had_missing"].sum())
    df = _impute_missing_values(dataset, df)
    df, duplicates_removed = _deduplicate(dataset, df)

    missing_after = int(df.isna().sum().sum())
    after_rows = int(len(df))

    report = DatasetQualityReport(
        dataset=dataset,
        before_rows=before_rows,
        after_rows=after_rows,
        duplicates_before=duplicates_before,
        duplicates_removed=duplicates_removed,
        missing_values_before=missing_before,
        missing_values_after=missing_after,
        product_names_canonicalized=canonicalized_count,
        rows_had_missing=rows_had_missing,
    )
    return df, report


def clean_all_datasets(
    input_dir: str | Path = "data/mock",
    output_dir: str | Path = "data/clean",
) -> dict[str, DatasetQualityReport]:
    source_dir = Path(input_dir)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    report_map: dict[str, DatasetQualityReport] = {}

    for dataset, file_name in DATASET_FILES.items():
        source_df = _load_dataset(dataset, source_dir)
        cleaned_df, report = _clean_single_dataset(dataset, source_df)
        cleaned_df.to_csv(target_dir / file_name, index=False)
        report_map[dataset] = report

    _write_quality_report(report_map, target_dir / "quality_report.json")
    return report_map


def _write_quality_report(report_map: dict[str, DatasetQualityReport], path: Path) -> None:
    serializable = {
        name: {
            "before_rows": report.before_rows,
            "after_rows": report.after_rows,
            "duplicates_before": report.duplicates_before,
            "duplicates_removed": report.duplicates_removed,
            "missing_values_before": report.missing_values_before,
            "missing_values_after": report.missing_values_after,
            "product_names_canonicalized": report.product_names_canonicalized,
            "rows_had_missing": report.rows_had_missing,
        }
        for name, report in report_map.items()
    }
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def _print_report(report_map: dict[str, DatasetQualityReport], output_dir: Path) -> None:
    print(f"Clean CSV output directory: {output_dir.resolve()}")
    print(f"Quality report: {(output_dir / 'quality_report.json').resolve()}")

    for dataset, report in report_map.items():
        print(
            f"{dataset}: before_rows={report.before_rows}, after_rows={report.after_rows}, "
            f"duplicates_removed={report.duplicates_removed}, "
            f"missing_before={report.missing_values_before}, missing_after={report.missing_values_after}, "
            f"canonicalized={report.product_names_canonicalized}, "
            f"rows_had_missing={report.rows_had_missing}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and canonicalize mock ERP CSV datasets with quality reporting."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/mock",
        help="Directory containing raw Step 2 CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/clean",
        help="Directory where cleaned CSV files will be written.",
    )
    args = parser.parse_args()

    report_map = clean_all_datasets(input_dir=args.input_dir, output_dir=args.output_dir)
    _print_report(report_map, Path(args.output_dir))


if __name__ == "__main__":
    main()
