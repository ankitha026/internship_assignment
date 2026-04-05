from __future__ import annotations

from fastapi import APIRouter, Body, Query
from pydantic import BaseModel, Field

from app.forecast.demand_forecast import forecast_7_day_demand, forecast_to_dict

router = APIRouter(prefix="/forecast", tags=["forecast"])


class ForecastRequest(BaseModel):
    product: str | None = Field(
        default=None,
        description="Canonical product name. If omitted, returns forecasts for all products.",
        examples=["Servo Motor"],
    )


@router.get(
    "",
    summary="Get 7-day forecast",
    description="Returns per-product demand forecasts. Use optional product query param to filter.",
)
def get_forecast(
    product: str | None = Query(
        default=None,
        description="Canonical product name (example: Servo Motor)",
    )
) -> dict:
    report = forecast_7_day_demand(product=product)
    return forecast_to_dict(report)


@router.post(
    "",
    summary="Post 7-day forecast request",
    description="Request forecast for one product or all products using JSON payload.",
)
def post_forecast(
    payload: ForecastRequest = Body(
        ...,
        examples={
            "all_products": {
                "summary": "Forecast all products",
                "value": {"product": None},
            },
            "single_product": {
                "summary": "Forecast one product",
                "value": {"product": "Servo Motor"},
            },
        },
    )
) -> dict:
    report = forecast_7_day_demand(product=payload.product)
    return forecast_to_dict(report)
