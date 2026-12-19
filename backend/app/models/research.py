from pydantic import BaseModel, Field
from typing import Optional, Literal
from datetime import datetime


class ResearchRequest(BaseModel):
    """Request payload sent by the frontend to create a research task."""
    topic: str = Field(
        ...,
        description="The main topic to research",
        examples=["Quantum computing advancements in 2024"],
    )
    instructions: Optional[str] = Field(
        None,
        description="Specific instructions for the AI",
        examples=["Focus only on hardware, ignore software"],
    )
    mode: Literal["quick", "deep"] = Field(
        "quick",
        description=(
            "Research mode: "
            "'quick' = bounded multi-source research (about 1 minute); "
            "'deep'  = broader multi-source research (about 2 minutes)"
        ),
    )


class ResearchResponse(BaseModel):
    """Immediate response returned after creating a task (before research completes)."""
    id: str
    topic: str
    status: str
    mode: str
    created_at: datetime


class PaperRankingItem(BaseModel):
    id: Optional[str] = None
    title: str
    abstract: Optional[str] = ""
    citations: Optional[int] = None
    year: Optional[int] = None
    source: Optional[str] = "Semantic Scholar"


class RankRequest(BaseModel):
    query: str
    papers: list[PaperRankingItem]
    top_k: Optional[int] = 10
    lambda_decay: Optional[float] = 0.10

