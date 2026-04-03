from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import text as sa_text

from src.models import HealthResponse, SearchRequest, SearchResponse
from src.retrieval.searcher import Searcher

router = APIRouter()


def get_searcher(request: Request) -> Searcher:
    return request.app.state.searcher


@router.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest, searcher: Searcher = Depends(get_searcher)) -> SearchResponse:
    try:
        return await searcher.search(body)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Search service unavailable: {e}")
    except Exception:
        import structlog
        structlog.get_logger().exception("search_endpoint_error", query=body.query[:50])
        raise HTTPException(status_code=500, detail="Search failed. Check server logs.")


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    state = request.app.state
    details: dict = {}
    issues: list[str] = []

    # Check DB
    try:
        async with state.engine.connect() as conn:
            await conn.execute(sa_text("SELECT 1"))
        details["db"] = True
    except Exception as e:
        details["db"] = False
        details["db_error"] = str(e)
        issues.append("database")

    # Check stats
    try:
        stats = await state.store.get_stats() if hasattr(state, "store") else {}
        details.update(stats)
    except Exception as e:
        details["stats_error"] = f"failed to query stats: {e}"
        issues.append("stats")

    # Check Ollama (skip if embeddings disabled)
    embedder = state.embedder if hasattr(state, "embedder") else None
    if embedder is not None:
        try:
            ollama_ok = await embedder.health_check()
            details["ollama"] = ollama_ok
            if not ollama_ok:
                issues.append("ollama")
        except Exception:
            details["ollama"] = False
            issues.append("ollama")
    else:
        details["embeddings"] = "disabled"

    # Chunk embedding coverage
    try:
        embed_stats = await state.store.get_chunk_embedding_stats() if hasattr(state, "store") else {}
        details["chunk_coverage"] = embed_stats
    except Exception:
        pass

    status = "ok" if not issues else "degraded"
    return HealthResponse(status=status, details=details)
