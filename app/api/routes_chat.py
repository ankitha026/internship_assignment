from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, description="User question")
    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation id for one clarification turn",
    )


class ChatCitation(BaseModel):
    dataset: str
    record_id: str
    score: float
    snippet: str


class ChatResponseModel(BaseModel):
    conversation_id: str
    answer: str
    confidence: str
    citations: list[ChatCitation] = []
    needs_clarification: bool = False
    clarification_question: str | None = None
    insufficient_data: bool = False


@router.post("", response_model=ChatResponseModel)
def chat(payload: ChatRequest, request: Request) -> ChatResponseModel:
    orchestrator = getattr(request.app.state, "chat_orchestrator", None)
    ready = getattr(request.app.state, "runtime_ready", False)

    if orchestrator is None or not ready:
        raise HTTPException(
            status_code=503,
            detail="Chat runtime not initialized. Check startup logs for index/model setup.",
        )

    result = orchestrator.ask(payload.query, conversation_id=payload.conversation_id)
    return ChatResponseModel(**asdict(result))
