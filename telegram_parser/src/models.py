from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results to return")
    group_ids: list[int] | None = None
    date_from: datetime | None = Field(
        default=None,
        description="Include chunks whose time span overlaps this range start (any overlap, not containment).",
    )
    date_to: datetime | None = Field(
        default=None,
        description="Include chunks whose time span overlaps this range end.",
    )
    context_hours: float | None = Field(
        default=None, ge=0.5, le=72,
        description="Hours of surrounding messages to include around each result",
    )


class ContextMessage(BaseModel):
    message_id: int
    date: datetime
    author_username: str | None
    author_name: str | None
    text: str


class SearchResult(BaseModel):
    chunk_id: int
    group_id: int
    group_name: str
    first_message_id: int
    last_message_id: int
    message_count: int
    date_from: datetime
    date_to: datetime
    text: str
    score: float
    context_messages: list[ContextMessage] = []


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total_retrieved: int
    total_returned: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    details: dict[str, Any] = {}
