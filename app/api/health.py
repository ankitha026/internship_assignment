from fastapi import APIRouter, Request

from app.config import settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    runtime_ready = getattr(request.app.state, "runtime_ready", False)
    runtime_status = getattr(request.app.state, "runtime_status", {})
    return {
        "status": "healthy",
        "app": settings.app_name,
        "environment": settings.app_env,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "runtime_ready": runtime_ready,
        "runtime_status": runtime_status,
    }
