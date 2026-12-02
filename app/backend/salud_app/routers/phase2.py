"""Phase 2 (payment propensity): the training-data overview, and the final models' scores for Salud's real calls."""

from fastapi import APIRouter, HTTPException, Query

from ..repositories import demo as demo_repo
from ..repositories import phase2 as repo
from ..schemas import Phase2Summary, PropensityDemo, PropensityScores, PropensityStory

router = APIRouter(prefix="/phase2", tags=["phase2"])


@router.get("/summary", response_model=Phase2Summary)
def summary() -> Phase2Summary:
    return repo.summary()


@router.get("/scores", response_model=PropensityScores)
def scores() -> PropensityScores:
    return repo.propensity_scores()


@router.get("/story", response_model=PropensityStory)
def story(call_id: str = Query(..., min_length=1, max_length=200)) -> PropensityStory:
    out = repo.call_story(call_id)
    if out is None:
        raise HTTPException(404, "No scored real call with that id")
    return out


@router.get("/demo", response_model=PropensityDemo)
def demo(call_id: str | None = Query(None, min_length=1, max_length=200)) -> PropensityDemo:
    """The live-demo page: the call picker and one real call with its before- and after-call scores and reasons."""
    out = demo_repo.demo(call_id)
    if out is None:
        raise HTTPException(404, "No scored real call with that id")
    return out
