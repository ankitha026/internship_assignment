from __future__ import annotations

import json

from app.forecast.demand_forecast import forecast_7_day_demand, forecast_to_dict


def main() -> None:
    print("=" * 60)
    print("Step 5 — 7-day Demand Forecast Smoke Test")
    print("=" * 60)

    # Test 1: single known product with good history
    print("\n[Test 1] Single product: Servo Motor")
    report = forecast_7_day_demand(product="Servo Motor")
    pf = report.products.get("Servo Motor")
    if pf:
        print(f"  history_days      : {pf.history_days}")
        print(f"  current_stock     : {pf.current_stock}")
        print(f"  reorder_threshold : {pf.reorder_threshold}")
        print(f"  reorder_alert     : {pf.reorder_alert}")
        print(f"  quality_notes     : {pf.data_quality_notes}")
        print("  7-day forecast    :")
        for d in pf.forecast:
            print(f"    {d.date}  qty={d.predicted_qty:>4}  confidence={d.confidence}  trend={d.trend}")
    else:
        print("  No forecast produced (product not in sales data).")

    # Test 2: all products — show summary only
    print("\n[Test 2] All products — summary")
    all_report = forecast_7_day_demand()
    for prod, pf in all_report.products.items():
        avg_qty = (
            sum(d.predicted_qty for d in pf.forecast) / len(pf.forecast)
            if pf.forecast else 0
        )
        print(
            f"  {prod:<22}  history={pf.history_days:>3}d  "
            f"avg_forecast_qty={avg_qty:>6.1f}  "
            f"confidence={pf.forecast[0].confidence if pf.forecast else 'n/a':<6}  "
            f"reorder_alert={pf.reorder_alert}"
        )

    # Test 3: serialization check
    print("\n[Test 3] JSON serialisation (Servo Motor)")
    d = forecast_to_dict(report)
    print(json.dumps(d["products"].get("Servo Motor", {}), indent=2))


if __name__ == "__main__":
    main()
