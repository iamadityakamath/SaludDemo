"""Phase 2 (payment propensity) overview from local files, aggregates only.

Reads `Phase 2/reports/pre_training_data.xlsx` (the master file: synthetic + Salud's real calls) and the saved feature
sets. Never returns individual rows: the master file includes Salud's real calls.
"""

from __future__ import annotations

import json

import pandas as pd

import psycopg

from .. import db
from ..config import get_settings
from ..schemas import Phase2Summary, PropensityScores

_cache: dict = {"mtime": None, "summary": None}


def _rate(s: pd.Series) -> float | None:
    s = pd.to_numeric(s.astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0}), errors="coerce")
    return round(float(s.mean()), 3) if s.notna().any() else None


def summary() -> Phase2Summary:
    s = get_settings()
    if not s.master_file.exists():
        return Phase2Summary(available=False)
    mtime = s.master_file.stat().st_mtime
    if _cache["mtime"] == mtime:
        return _cache["summary"]
    m = pd.read_excel(s.master_file)
    usable = m["label_usable"].astype(str).str.lower() == "true"
    post = m["post_call_row"].astype(str).str.lower() == "true"
    parts = []
    for (dtype, split), g in m.groupby(["data_type", "split"]):
        gu = usable.loc[g.index]
        parts.append({
            "data_type": dtype, "split": split, "calls": int(len(g)), "patients": int(g["guarantor_id"].nunique()),
            "usable": int(gu.sum()), "pay_rate_pre_call": _rate(g.loc[gu, "paid_30d"]),
            "pay_rate_post_call": _rate(g.loc[gu & post.loc[g.index], "paid_after_call_30d"]),
        })
    as_of = pd.to_datetime(m["as_of"], errors="coerce")
    sets = json.loads(s.feature_sets_file.read_text())["sets"] if s.feature_sets_file.exists() else {}
    out = Phase2Summary(available=True, rows=int(len(m)), by_part=parts,
                        date_range={"first_call": str(as_of.min().date()) if as_of.notna().any() else None,
                                    "last_call": str(as_of.max().date()) if as_of.notna().any() else None},
                        feature_sets=sets)
    _cache.update(mtime=mtime, summary=out)
    return out


def propensity_scores() -> PropensityScores:
    """The current scoring run of the final models on Salud's real calls (written by `salud-propensity score-real`)."""
    try:
        runs = db.fetch_all("SELECT run_id, created_at, created_by, model, settings, checks, metrics "
                            "FROM phase2.score_runs WHERE is_current")
    except psycopg.errors.UndefinedTable:
        return PropensityScores(available=False, reason="The propensity tables don't exist yet: run `salud-propensity score-real`.")
    if not runs:
        return PropensityScores(available=False, reason="No scoring run yet: run `salud-propensity score-real`.")
    run = runs[0]
    calls = db.fetch_all(
        "SELECT call_id, target, tcn_record_id, call_at, channel, history, scored, not_scored_reason, probability, score, "
        "tier, points, reasons_down, reasons_up, outcome_known, paid, rule_score FROM phase2.real_call_scores "
        "WHERE run_id = %s ORDER BY target, probability DESC NULLS LAST, call_at", (run["run_id"],))
    for c in calls:
        c["call_at"] = c["call_at"].isoformat() if c["call_at"] else None
    run["created_at"] = run["created_at"].isoformat()
    return PropensityScores(available=True, run=run, calls=calls)
