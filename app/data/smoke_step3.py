from __future__ import annotations

import json

from app.data.api_layer import (
    get_commissions_data,
    get_employee_tasks,
    get_inventory_data,
    get_sales_data,
)


def _print_summary(name: str, payload: dict) -> None:
    print(f"\n{name}")
    print(json.dumps(payload["meta"], indent=2, default=str))
    sample = payload["data"][0] if payload["data"] else {}
    print("sample:", json.dumps(sample, indent=2, default=str))


def main() -> None:
    _print_summary(
        "get_sales_data",
        get_sales_data(start_date="2026-02-01", product="servo-motor", limit=5),
    )
    _print_summary(
        "get_inventory_data",
        get_inventory_data(below_reorder_only=True, limit=5),
    )
    _print_summary(
        "get_employee_tasks",
        get_employee_tasks(task_status="pending", deadline_before="2026-04-30", limit=5),
    )
    _print_summary(
        "get_commissions_data",
        get_commissions_data(min_sales_amount=10000, period="2026-03-01", limit=5),
    )


if __name__ == "__main__":
    main()
