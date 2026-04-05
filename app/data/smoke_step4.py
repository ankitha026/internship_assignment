from __future__ import annotations

import json

from app.data.cleaning import clean_all_datasets


def main() -> None:
    report_map = clean_all_datasets(input_dir="data/mock", output_dir="data/clean")
    print("Step 4 quality report summary")
    for dataset, report in report_map.items():
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "before_rows": report.before_rows,
                    "after_rows": report.after_rows,
                    "duplicates_removed": report.duplicates_removed,
                    "missing_values_before": report.missing_values_before,
                    "missing_values_after": report.missing_values_after,
                    "product_names_canonicalized": report.product_names_canonicalized,
                    "rows_had_missing": report.rows_had_missing,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
