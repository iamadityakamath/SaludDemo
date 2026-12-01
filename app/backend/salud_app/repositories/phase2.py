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
from ..schemas import Phase2Summary, PropensityScores, PropensityStory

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


_SCORE_COLS = ("call_id, target, tcn_record_id, call_at, channel, history, scored, not_scored_reason, probability, score, "
               "tier, points, reasons_down, reasons_up, outcome_known, paid, rule_score")


def _iso(v):
    return v.isoformat() if v is not None else None


def call_story(call_id: str) -> PropensityStory | None:
    """A real call's story from Salud's tables (schema final) and its current scores (schema phase2). Day offsets are
    calendar days from the call day, the same day granularity the model's features use: history is before day 0,
    the outcome window is day 0 to 30 (before the call) or day 1 to 30 (after it)."""
    scores = db.fetch_all(
        f"SELECT {_SCORE_COLS} FROM phase2.real_call_scores s JOIN phase2.score_runs r ON r.run_id = s.run_id AND r.is_current "
        "WHERE s.call_id = %s", (call_id,))
    if not scores:
        return None
    by_target = {s["target"]: s for s in scores}
    for s in scores:
        s["call_at"] = _iso(s["call_at"])
    ch = db.fetch_all(
        'SELECT ch."salud_GuarantorId" AS guarantor, ch."salud_DateandTimeofContact" AS at, ch."salud_ConnectionType" AS channel, '
        'ch."salud_Contact_Type" AS contact_type, ch."salud_CallDisposition" AS disposition, ch."salud_CollectionResult" AS result, '
        'ch."salud_ActionsTaken" AS actions, ch."salud_PaymentAmount" AS paid_on_call, ch."salud_AgentCallTalkDuration" AS talk_seconds, '
        'ch."salud_inquireaboutfinancialassistance" AS asked_fa, ch."salud_TransferredTo" AS transferred_to, a.summary AS ai_summary, '
        'a.outcome AS ai_outcome FROM final.contact_history ch '
        'LEFT JOIN final.transcripts t ON t."salud_TCNRecordID" = ch."salud_TCNRecordID" '
        "LEFT JOIN phase1.ai_analyses a ON a.call_id = COALESCE(t.phase1_call_id, 'salud/' || t.file_name) "
        'WHERE ch."salud_gphpvcontacthistoryId" = %s', (call_id,))
    if not ch:
        return None
    c = ch[0]
    day0 = c["at"].date()
    off = lambda d: (d.date() - day0).days if d is not None else None  # noqa: E731
    accounts = db.fetch_all(
        'SELECT "salud_HBPB" AS kind, "salud_PlacementDate" AS placed, "salud_DischargeDate" AS discharged, '
        '"salud_PlacementPatientBalance" AS balance FROM final.accounts WHERE "salud_GuarantorId" = %s ORDER BY 2', (c["guarantor"],))
    tx = db.fetch_all(
        'SELECT "salud_PostDate" AS at, "salud_Amount" AS amount, "salud_TXNType" AS txn, "salud_PaymentType" AS payer '
        'FROM final.transactions WHERE "salud_Guarantor" = %s ORDER BY 1', (c["guarantor"],))
    events = []
    for a in accounts:
        if a["placed"] is not None and off(a["placed"]) <= 30:
            events.append({"day": off(a["placed"]), "date": _iso(a["placed"]), "kind": "placement",
                           "label": "Hospital account placed" if (a["kind"] or "").upper().startswith("H") else "Physician account placed",
                           "amount": float(a["balance"] or 0)})
    for x in tx:
        d = off(x["at"])
        if d is None or d > 30:
            continue
        kind = ("patient_payment" if x["txn"] == "Payment" and x["payer"] == "Patient Payment" else
                "insurance_payment" if x["txn"] == "Payment" else "adjustment")
        events.append({"day": d, "date": _iso(x["at"]), "kind": kind, "amount": abs(float(x["amount"] or 0)),
                       "label": {"patient_payment": "Patient payment", "insurance_payment": "Insurance payment",
                                 "adjustment": "Adjustment"}[kind]})
    events.sort(key=lambda e: (e["day"], e["kind"]))
    before = [e for e in events if e["day"] < 0]
    pays = [e for e in before if e["kind"] == "patient_payment"]
    placed = [a for a in accounts if a["placed"] is not None and off(a["placed"]) <= 0]
    patient = {
        "accounts": len(placed),
        "hospital_accounts": sum(1 for a in placed if (a["kind"] or "").upper().startswith("H")),
        "physician_accounts": sum(1 for a in placed if not (a["kind"] or "").upper().startswith("H")),
        "balance_placed": round(sum(float(a["balance"] or 0) for a in placed), 2),
        # debt age as the model computes it: whole days from the placement's timestamp to the call's
        "first_placed_days": (c["at"] - min(a["placed"] for a in placed)).days if placed else None,
        "newest_placed_days": (c["at"] - max(a["placed"] for a in placed)).days if placed else None,
        "payments_before": len(pays), "paid_before": round(sum(e["amount"] for e in pays), 2),
        "payments_90d": sum(1 for e in pays if e["day"] >= -90),
        "last_payment_days": -pays[-1]["day"] if pays else None,
        "insurance_payments_before": sum(1 for e in before if e["kind"] == "insurance_payment"),
        "adjustments_before": sum(1 for e in before if e["kind"] == "adjustment"),
        "first_payment_after_day": next((e["day"] for e in events if e["kind"] == "patient_payment" and e["day"] >= 0), None),
    }
    call = {k: (float(v) if k in ("paid_on_call", "talk_seconds") and v is not None else v) for k, v in c.items() if k != "guarantor"}
    call["at"] = _iso(c["at"])
    call["actions"] = [a.strip() for a in (c["actions"] or "").split(";") if a.strip()]
    try:   # every model's score for this call (Compare models); absent before migration 012
        models = db.fetch_all(
            "SELECT m.target, m.model, m.probability, m.tier FROM phase2.real_call_model_scores m "
            "JOIN phase2.score_runs r ON r.run_id = m.run_id AND r.is_current WHERE m.call_id = %s ORDER BY m.target, m.model", (call_id,))
    except psycopg.errors.UndefinedTable:
        models = []
    return PropensityStory(call=call, patient=patient, events=events, scores={"pre": by_target.get("pre"), "post": by_target.get("post")},
                           model_scores=models)
