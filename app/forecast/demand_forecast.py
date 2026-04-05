from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Minimum days of sales history required to produce a medium or better forecast.
MIN_HISTORY_DAYS_GOOD = 30
# Absolute minimum before we can forecast at all.
MIN_HISTORY_DAYS_LOW = 7

CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_LOW = "low"


@dataclass
class DayForecast:
    date: str                   # ISO date string
    predicted_qty: int
    confidence: str             # high | medium | low
    trend: str                  # up | stable | down


@dataclass
class ProductForecast:
    product: str
    forecast: list[DayForecast]
    history_days: int
    data_quality_notes: list[str]
    reorder_alert: bool
    current_stock: float | None = None
    reorder_threshold: float | None = None


@dataclass
class ForecastReport:
    generated_at: str
    products: dict[str, ProductForecast] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_sales(sales_path: Path) -> pd.DataFrame:
    df = pd.read_csv(sales_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    # Drop rows where date or quantity is unrecoverable.
    df = df.dropna(subset=["date", "quantity"])
    return df


def _load_inventory(inventory_path: Path) -> pd.DataFrame:
    df = pd.read_csv(inventory_path)
    df["stock_level"] = pd.to_numeric(df["stock_level"], errors="coerce")
    df["reorder_threshold"] = pd.to_numeric(df["reorder_threshold"], errors="coerce")
    return df


def _build_daily_series(product_df: pd.DataFrame) -> pd.Series:
    """Aggregate daily total quantity sold for a single product."""
    daily = (
        product_df.groupby("date")["quantity"]
        .sum()
        .sort_index()
    )
    # Fill any internal gaps with the median so the series stays continuous.
    if len(daily) > 1:
        full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full_range, fill_value=np.nan)
        daily = daily.fillna(daily.median())
    return daily


def _remove_outliers(series: pd.Series) -> tuple[pd.Series, int]:
    """Remove values beyond 3 standard deviations; return cleaned series and count removed."""
    if len(series) < 4:
        return series, 0
    mean = series.mean()
    std = series.std()
    if std == 0:
        return series, 0
    mask = (series - mean).abs() <= 3 * std
    removed = int((~mask).sum())
    return series[mask], removed


def _weighted_moving_average(series: pd.Series, window: int = 14) -> float:
    """Weighted moving average, heavier weight on recent observations."""
    tail = series.tail(window)
    n = len(tail)
    if n == 0:
        return 0.0
    weights = np.linspace(0.5, 1.5, n)
    weights /= weights.sum()
    return float(np.dot(tail.values, weights))


def _trend_factor(series: pd.Series) -> tuple[float, str]:
    """
    Calculate slope as (recent 7-day avg – prior 7-day avg) / prior 7-day avg.
    Returns (slope_ratio, trend_label).
    """
    if len(series) < 14:
        return 0.0, "stable"
    last_7 = series.tail(7).mean()
    prev_7 = series.iloc[-14:-7].mean()
    if prev_7 == 0:
        return 0.0, "stable"
    ratio = (last_7 - prev_7) / prev_7
    label = "up" if ratio > 0.05 else "down" if ratio < -0.05 else "stable"
    return float(ratio), label


def _dow_factors(series: pd.Series) -> dict[int, float]:
    """
    Day-of-week multipliers relative to overall average.
    Only applied if series has > 30 days (otherwise not reliable).
    """
    if len(series) < 30:
        return {}
    df_tmp = series.to_frame(name="qty")
    df_tmp["dow"] = df_tmp.index.dayofweek
    overall_avg = df_tmp["qty"].mean()
    if overall_avg == 0:
        return {}
    dow_avg = df_tmp.groupby("dow")["qty"].mean()
    factors = {}
    for dow in range(7):
        avg = dow_avg.get(dow, overall_avg)
        factor = avg / overall_avg
        # Only use factor if deviation is meaningful (> 10%).
        factors[dow] = factor if abs(factor - 1.0) > 0.10 else 1.0
    return factors


def _assign_confidence(
    history_days: int,
    outliers_removed: int,
    series_length: int,
    had_missing_fraction: float,
) -> str:
    if history_days < MIN_HISTORY_DAYS_LOW:
        return CONFIDENCE_LOW
    if history_days < MIN_HISTORY_DAYS_GOOD:
        return CONFIDENCE_LOW
    if had_missing_fraction > 0.2 or outliers_removed > max(3, series_length * 0.1):
        return CONFIDENCE_MEDIUM
    if history_days >= MIN_HISTORY_DAYS_GOOD:
        return CONFIDENCE_HIGH
    return CONFIDENCE_MEDIUM


def _forecast_product(
    product: str,
    product_df: pd.DataFrame,
    inventory_row: pd.Series | None,
    today: date,
) -> ProductForecast:
    quality_notes: list[str] = []

    # — provenance notes collected from cleaning flags —
    if "had_missing" in product_df.columns:
        missing_frac = product_df["had_missing"].astype(bool).mean()
        if missing_frac > 0:
            quality_notes.append(
                f"{missing_frac:.0%} of rows had missing values before cleaning"
            )
    else:
        missing_frac = 0.0

    if "renamed_from" in product_df.columns:
        renamed = product_df["renamed_from"].dropna()
        renamed = renamed[renamed != ""]
        if not renamed.empty:
            unique_variants = renamed.unique().tolist()[:3]
            quality_notes.append(
                f"Inconsistent naming resolved from: {unique_variants}"
            )

    if "is_duplicate" in product_df.columns:
        dup_count = int(product_df["is_duplicate"].astype(bool).sum())
        if dup_count:
            quality_notes.append(f"{dup_count} duplicate rows removed before forecasting")

    # — build daily demand series —
    daily = _build_daily_series(product_df)
    history_days = int((daily.index.max() - daily.index.min()).days + 1) if len(daily) > 0 else 0

    if history_days < MIN_HISTORY_DAYS_LOW:
        quality_notes.append("Insufficient history — forecast is illustrative only.")
        day_forecasts = [
            DayForecast(
                date=(today + timedelta(days=i)).isoformat(),
                predicted_qty=0,
                confidence=CONFIDENCE_LOW,
                trend="stable",
            )
            for i in range(1, 8)
        ]
        return ProductForecast(
            product=product,
            forecast=day_forecasts,
            history_days=history_days,
            data_quality_notes=quality_notes,
            reorder_alert=False,
            current_stock=float(inventory_row["stock_level"]) if inventory_row is not None else None,
            reorder_threshold=float(inventory_row["reorder_threshold"]) if inventory_row is not None else None,
        )

    # — outlier removal —
    cleaned_series, outliers_removed = _remove_outliers(daily)
    if outliers_removed:
        quality_notes.append(f"{outliers_removed} spike/drop outliers capped before forecasting")

    baseline = _weighted_moving_average(cleaned_series, window=min(14, len(cleaned_series)))
    slope, trend_label = _trend_factor(cleaned_series)
    dow_multipliers = _dow_factors(cleaned_series)
    confidence = _assign_confidence(
        history_days=history_days,
        outliers_removed=outliers_removed,
        series_length=len(cleaned_series),
        had_missing_fraction=missing_frac,
    )

    day_forecasts: list[DayForecast] = []
    for i in range(1, 8):
        forecast_date = today + timedelta(days=i)
        dow = forecast_date.weekday()

        qty = baseline * (1.0 + slope)
        dow_factor = dow_multipliers.get(dow, 1.0)
        qty *= dow_factor
        qty = max(0, round(qty))

        day_forecasts.append(
            DayForecast(
                date=forecast_date.isoformat(),
                predicted_qty=int(qty),
                confidence=confidence,
                trend=trend_label,
            )
        )

    # — reorder risk: if average forecast < reorder threshold —
    reorder_alert = False
    current_stock = None
    reorder_threshold = None
    if inventory_row is not None:
        current_stock = float(inventory_row["stock_level"]) if not pd.isna(inventory_row["stock_level"]) else None
        reorder_threshold = float(inventory_row["reorder_threshold"]) if not pd.isna(inventory_row["reorder_threshold"]) else None
        if current_stock is not None and reorder_threshold is not None:
            total_forecast_demand = sum(d.predicted_qty for d in day_forecasts)
            projected_stock = current_stock - total_forecast_demand
            reorder_alert = projected_stock < reorder_threshold

    return ProductForecast(
        product=product,
        forecast=day_forecasts,
        history_days=history_days,
        data_quality_notes=quality_notes,
        reorder_alert=reorder_alert,
        current_stock=current_stock,
        reorder_threshold=reorder_threshold,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def forecast_7_day_demand(
    product: str | None = None,
    sales_path: str | Path = "data/clean/sales.csv",
    inventory_path: str | Path = "data/clean/inventory.csv",
) -> ForecastReport:
    """
    Produce a 7-day demand forecast for one or all products.

    Parameters
    ----------
    product:
        Canonical product name. If None, forecast all products.
    sales_path:
        Path to the cleaned sales CSV (Step 4 output).
    inventory_path:
        Path to the cleaned inventory CSV (Step 4 output).

    Returns
    -------
    ForecastReport with per-product forecasts, confidence, and reorder alerts.
    """
    sales_df = _load_sales(Path(sales_path))
    inventory_df = _load_inventory(Path(inventory_path))

    products_to_run: list[str] = (
        [product] if product else sorted(sales_df["product"].dropna().unique().tolist())
    )
    today = date.today()
    report = ForecastReport(generated_at=today.isoformat())

    for prod in products_to_run:
        prod_sales = sales_df[sales_df["product"] == prod].copy()

        # Match inventory: latest record for this product.
        inv_matches = inventory_df[inventory_df["product"] == prod]
        inv_row = (
            inv_matches.sort_values("last_updated", ascending=False).iloc[0]
            if not inv_matches.empty
            else None
        )

        report.products[prod] = _forecast_product(prod, prod_sales, inv_row, today)

    return report


def forecast_to_dict(report: ForecastReport) -> dict[str, Any]:
    """Serialise ForecastReport to a plain dict suitable for JSON or API responses."""
    result: dict[str, Any] = {
        "generated_at": report.generated_at,
        "products": {},
    }
    for prod, pf in report.products.items():
        result["products"][prod] = {
            "history_days": pf.history_days,
            "current_stock": pf.current_stock,
            "reorder_threshold": pf.reorder_threshold,
            "reorder_alert": pf.reorder_alert,
            "data_quality_notes": pf.data_quality_notes,
            "forecast": [
                {
                    "date": d.date,
                    "predicted_qty": d.predicted_qty,
                    "confidence": d.confidence,
                    "trend": d.trend,
                }
                for d in pf.forecast
            ],
        }
    return result
