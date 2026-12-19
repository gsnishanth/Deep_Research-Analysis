import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from app.models.research import ResearchRequest, ResearchResponse, RankRequest
from app.core.database import get_database
from app.api.auth import require_current_user
from app.services.bounded_research import run_quick_research_task, run_deep_research_task
from app.services.ranker import (
    rank_papers,
    W_RELEVANCE,
    W_CITATION,
    W_RECENCY,
    W_AUTHORITY,
    DEFAULT_LAMBDA_DECAY,
    CROSS_ENCODER_MODEL,
    AUTHORITY_MAP,
)

router = APIRouter(prefix="/api/research", tags=["Research"])


@router.get("/ranking-model", tags=["Ranking Model"])
async def get_ranking_model_metadata():
    """Returns technical metadata and signal weights for the ranking model."""
    return {
        "model": "Deep Research Analysis Ranking Model",
        "cross_encoder": CROSS_ENCODER_MODEL,
        "weights": {
            "relevance": W_RELEVANCE,
            "citation_impact": W_CITATION,
            "recency": W_RECENCY,
            "authority": W_AUTHORITY,
        },
        "recency_lambda_decay": DEFAULT_LAMBDA_DECAY,
        "authority_policy": AUTHORITY_MAP,
        "formula": "Final score uses available signals; configured weights are renormalized when metadata is missing",
    }


@router.post("/rank", tags=["Ranking Model"])
async def rank_papers_endpoint(request: RankRequest):
    """
    Ranks a list of candidate research papers against a query using
    the 4-factor hybrid ranking algorithm (Cross-Encoder relevance,
    logarithmic citation impact, exponential recency decay, source authority).
    """
    papers_dict_list = [p.model_dump() for p in request.papers]
    ranked = rank_papers(
        query=request.query,
        papers=papers_dict_list,
        top_k=request.top_k or 10,
        lambda_decay=request.lambda_decay or DEFAULT_LAMBDA_DECAY,
    )
    return {
        "query": request.query,
        "total_evaluated": len(request.papers),
        "top_k": len(ranked),
        "results": ranked,
    }


@router.get("/", response_model=list)
async def list_research_tasks(limit: int = 30, user: dict = Depends(require_current_user)):
    """List the most recent research tasks (newest first) for sidebar history."""
    db = get_database()
    if db is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    cursor = db["research_tasks"].find(
        {"owner_email": user["email"]},
        {"_id": 1, "topic": 1, "status": 1, "created_at": 1, "mode": 1}
    ).sort("created_at", -1).limit(limit)

    tasks = []
    async for doc in cursor:
        tasks.append({
            "id":         doc["_id"],
            "topic":      doc["topic"],
            "status":     doc["status"],
            "mode":       doc.get("mode", "quick"),
            "created_at": doc.get("created_at"),
        })
    return tasks

@router.post("/", response_model=ResearchResponse)
async def create_research_task(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(require_current_user),
):
    """
    Create a new research task.
    Quick research targets 55 seconds; deep research targets 112 seconds.
    Slow stages are bounded and return available sources with an explicit partial-results note.
    """
    db = get_database()
    if db is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    task_id = str(uuid.uuid4())
    now     = datetime.now(timezone.utc)

    research_doc = {
        "_id":          task_id,
        "owner_email":  user["email"],
        "topic":        request.topic,
        "instructions": request.instructions,
        "mode":         request.mode,
        "status":       "pending",
        "progress_step": "Queued...",
        "progress_details": {},
        "created_at":   now,
        "results":      None,
        "source_stats": None,
    }

    await db["research_tasks"].insert_one(research_doc)

    # Route to the correct agent based on mode
    if request.mode == "deep":
        background_tasks.add_task(
            run_deep_research_task, task_id, request.topic, request.instructions
        )
    else:
        background_tasks.add_task(
            run_quick_research_task, task_id, request.topic, request.instructions
        )

    return ResearchResponse(
        id=task_id,
        topic=request.topic,
        status="pending",
        mode=request.mode,
        created_at=now,
    )


@router.get("/{task_id}")
async def get_research_status(task_id: str, user: dict = Depends(require_current_user)):
    """Get the current status, progress, and results of a research task."""
    db = get_database()
    if db is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    doc = await db["research_tasks"].find_one({"_id": task_id, "owner_email": user["email"]})
    if not doc:
        raise HTTPException(status_code=404, detail="Task not found")

    return {
        "id":                 doc["_id"],
        "topic":              doc["topic"],
        "instructions":       doc.get("instructions"),
        "mode":               doc.get("mode", "quick"),
        "status":             doc["status"],
        "progress_step":      doc.get("progress_step", ""),
        "progress_details":   doc.get("progress_details", {}),
        "results":            doc.get("results"),
        "source_stats":       doc.get("source_stats"),
        "ranked_papers":      doc.get("ranked_papers", []),
        "ranked_web":         doc.get("ranked_web", []),
        "ranking_model_info": doc.get("ranking_model_info", {}),
        "summary_note":       doc.get("summary_note"),
        "duration_seconds":   doc.get("duration_seconds"),
        "created_at":         doc["created_at"],
    }



@router.delete("/{task_id}", status_code=204)
async def delete_research_task(task_id: str, user: dict = Depends(require_current_user)):
    """Delete a research task from the database."""
    db = get_database()
    if db is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    result = await db["research_tasks"].delete_one(
        {"_id": task_id, "owner_email": user["email"]}
    )
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Task not found")

