"""Response shapes of the API (also the contract for the frontend's `src/api/types.ts`)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    phase2_master_file: bool


class Phase2Summary(BaseModel):
    available: bool
    rows: int = 0
    by_part: list[dict] = []                  # rows, patients, usable rows and pay rates per data part
    date_range: dict[str, str | None] = {}
    feature_sets: dict[str, dict[str, list[str]]] = {}


class PropensityScores(BaseModel):
    """Payment propensity for Salud's real calls (phase2 tables): the current scoring run and its calls."""
    available: bool
    reason: str | None = None                 # why not available (tables missing, no run yet)
    run: dict = {}                            # run_id, created_at, model, settings, checks, metrics
    calls: list[dict] = []                    # one row per real call and target


class PropensityStory(BaseModel):
    """One real call told as a story: the patient's accounts and payments, the call, and its scores before and after."""
    call: dict                                 # when, channel, disposition, result, actions, talk time, AI summary
    patient: dict                              # accounts and history totals as of the call day
    events: list[dict]                         # placements, payments, insurance payments, adjustments (day offsets)
    scores: dict                               # {"pre": row, "post": row or None} from phase2.real_call_scores
    model_scores: list[dict] = []              # every model's probability for this call: [{target, model, probability, tier}]


class PropensityDemo(BaseModel):
    """The live-demo page: every scored real call to pick from, and one call in full (no dates, IDs or transcripts)."""
    available: bool
    reason: str | None = None
    calls: list[dict] = []                     # picker: call_id, label, history, channel, pre and post chance
    examples: list[dict] = []                  # named calls to present: call_id, title
    headline: dict = {}                        # per target: model and rule AUC on the real calls, calls with an outcome
    current: dict = {}                         # patient, events, call, pre, post (score, points, base), outcome
