"""Phase 2 (payment propensity): the training-data overview, and the final models' scores for Salud's real calls."""

from fastapi import APIRouter

from ..repositories import phase2 as repo
from ..schemas import Phase2Summary, PropensityScores

router = APIRouter(prefix="/phase2", tags=["phase2"])


@router.get("/summary", response_model=Phase2Summary)
def summary() -> Phase2Summary:
    return repo.summary()


@router.get("/scores", response_model=PropensityScores)
def scores() -> PropensityScores:
    return repo.propensity_scores()
