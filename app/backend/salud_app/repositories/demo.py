"""The live-demo page (GET /api/phase2/demo): one real call on one screen, before and after the call.

Built on the existing Phase 2 reads (`propensity_scores`, `call_story`) without changing them. Made for presenting:
no call dates, record IDs or transcripts leave this endpoint, only day offsets, the call's facts and its AI summary.
"""

from __future__ import annotations

import psycopg

from .. import db
from . import phase2 as repo
from ..schemas import PropensityDemo

TIER_RANGE = {"A+": "80%+", "A": "65–80%", "B": "50–65%", "C": "35–50%", "D": "20–35%", "E": "under 20%"}
_SCORE_KEEP = ("score", "probability", "tier", "points", "reasons_down", "reasons_up", "outcome_known", "paid")


def _channel(c: str | None) -> str:
    if not c:
        return "—"
    return ("Called in" if c.startswith("Inbound") else "Campaign call" if "Campaign" in c
            else "Manual call" if "Manual" in c else "No connection")


def _examples(pre: list[dict], post: dict[str, dict]) -> list[dict]:
    """Telling calls to present, in story order (the same picks as the Patient story page)."""
    out: list[dict] = []

    def add(rows: list[dict], key, title: str, reverse: bool = True) -> None:
        rows = [r for r in rows if r["call_id"] not in {o["call_id"] for o in out}]
        if rows:
            out.append({"call_id": sorted(rows, key=key, reverse=reverse)[0]["call_id"], "title": title})

    jump = lambda c: (post[c["call_id"]]["score"] - c["score"]) if c["call_id"] in post else -1e9  # noqa: E731
    plan = lambda c: ((post.get(c["call_id"], {}).get("points") or {}).get("Payment plan set up on the call") or {}).get("points", 0)  # noqa: E731
    prob = lambda c: c["probability"] or 0  # noqa: E731
    add(pre, prob, "A steady payer")
    add([c for c in pre if plan(c) > 0], jump, "A payment plan on the call")
    add([c for c in pre if c["history"] == "never paid" and c["paid"] is True], prob, "Never paid, then paid")
    add([c for c in pre if c["history"] == "never paid" and "Campaign" in (c["channel"] or "")], prob, "Never paid, campaign call")
    add([c for c in pre if c["paid"] is False], prob, "High score, didn't pay")
    add([c for c in pre if c["call_id"] in post], jump, "The call lowered the score", reverse=False)
    return out


def _score(row: dict | None) -> dict | None:
    if not row or not row.get("scored"):
        return None
    out = {k: row.get(k) for k in _SCORE_KEEP}
    pts = row.get("points") or {}
    out["base"] = round(float(row["score"]) - sum(float(v["points"]) for v in pts.values()), 1)   # score = base + points
    out["band_range"] = TIER_RANGE.get(row.get("tier") or "", "")
    return out


def _dashboard_id(call_id: str) -> str | None:
    """The call's ID in the call-review dashboard (phase1.calls), so the page can open its sentiment and QA review."""
    try:
        rows = db.fetch_all(
            "SELECT p.call_id FROM final.contact_history ch "
            'JOIN final.transcripts t ON t."salud_TCNRecordID" = ch."salud_TCNRecordID" '
            "JOIN phase1.calls p ON p.call_id = COALESCE(t.phase1_call_id, 'salud/' || t.file_name) "
            'WHERE ch."salud_gphpvcontacthistoryId" = %s LIMIT 1', (call_id,))
    except psycopg.Error:
        return None
    return rows[0]["call_id"] if rows else None


def _patients(call_ids: list[str]) -> dict[str, tuple[str, object]]:
    """Each call's patient (guarantor) and time, to group a patient's calls. Stays on the server: only labels and day
    offsets reach the page."""
    try:
        rows = db.fetch_all('SELECT "salud_gphpvcontacthistoryId" AS id, "salud_GuarantorId" AS g, "salud_DateandTimeofContact" AS at '
                            'FROM final.contact_history WHERE "salud_gphpvcontacthistoryId" = ANY(%s)', (call_ids,))
    except psycopg.Error:
        return {}
    return {r["id"]: (r["g"], r["at"]) for r in rows}


def _when(at, cur) -> str:
    days = (at.date() - cur.date()).days
    if days == 0:
        return "This call" if at == cur else "Same day, earlier" if at < cur else "Same day, later"
    return f"{abs(days)} day{'' if abs(days) == 1 else 's'} {'before' if days < 0 else 'after'}"


def demo(call_id: str | None = None) -> PropensityDemo | None:
    """The call picker (every scored real call, plus named examples) and one call in full. None if `call_id` is unknown."""
    s = repo.propensity_scores()
    if not s.available:
        return PropensityDemo(available=False, reason=s.reason)
    pre = sorted([c for c in s.calls if c["target"] == "pre" and c["scored"]], key=lambda c: -(c["probability"] or 0))
    post = {c["call_id"]: c for c in s.calls if c["target"] == "post" and c["scored"]}
    label = {c["call_id"]: f"Call {i + 1}" for i, c in enumerate(pre)}   # the same names as the Patient story page
    examples = _examples(pre, post)
    who = _patients([c["call_id"] for c in pre])
    patient: dict[str, str] = {}                                         # guarantor -> "Patient N", in picker order
    for c in pre:
        if c["call_id"] in who:
            patient.setdefault(who[c["call_id"]][0], f"Patient {len(patient) + 1}")
    calls_of: dict[str, list[str]] = {}
    for c in pre:
        if c["call_id"] in who:
            calls_of.setdefault(who[c["call_id"]][0], []).append(c["call_id"])
    multi = [ids for ids in calls_of.values() if len(ids) > 1]
    if multi and not any(x["call_id"] in multi[0] for x in examples):
        examples.append({"call_id": min(multi[0], key=lambda i: who[i][1]), "title": "Same patient, two calls" if len(multi[0]) == 2
                         else f"Same patient, {len(multi[0])} calls"})
    pat = lambda cid: patient.get(who[cid][0]) if cid in who else None   # noqa: E731
    n_calls = lambda cid: len(calls_of.get(who[cid][0], [])) if cid in who else 1   # noqa: E731
    picker = [{"call_id": c["call_id"], "label": label[c["call_id"]], "history": c["history"], "channel": _channel(c["channel"]),
               "pre": c["probability"], "post": post[c["call_id"]]["probability"] if c["call_id"] in post else None,
               "patient": pat(c["call_id"]), "patient_calls": n_calls(c["call_id"])}
              for c in pre]
    if call_id is None:
        call_id = examples[0]["call_id"] if examples else (pre[0]["call_id"] if pre else None)
    if call_id is None:
        return PropensityDemo(available=False, reason="No scored real calls yet.")
    if call_id not in label:
        return None
    st = repo.call_story(call_id)
    if st is None:
        return None
    c = st.call
    call = {"channel": c.get("channel"), "channel_short": _channel(c.get("channel")), "contact_type": c.get("contact_type"),
            "reached": c.get("disposition"), "result": c.get("result"), "actions": c.get("actions") or [],
            "paid_on_call": c.get("paid_on_call"), "talk_seconds": c.get("talk_seconds"), "asked_fa": c.get("asked_fa"),
            "ai_summary": c.get("ai_summary"), "ai_outcome": c.get("ai_outcome"), "dashboard_id": _dashboard_id(call_id)}
    events = [{k: e[k] for k in ("day", "kind", "label", "amount")} for e in st.events]    # day offsets only, no dates
    pre_row, post_row = st.scores.get("pre"), st.scores.get("post")
    known = bool(pre_row and pre_row.get("outcome_known"))
    m = s.run.get("metrics", {})
    headline = {t: {"model_auc": m[t]["model_auc"]["auc"], "rule_auc": m[t]["rule_auc"]["auc"], "with_outcome": m[t]["with_outcome"]}
                for t in ("pre", "post") if isinstance(m.get(t), dict) and "model_auc" in m[t]}
    pre_by = {c["call_id"]: c for c in pre}
    same = sorted(calls_of.get(who[call_id][0], [call_id]) if call_id in who else [call_id], key=lambda i: who[i][1] if i in who else 0)
    patient_calls = [{"call_id": i, "label": label[i], "when": _when(who[i][1], who[call_id][1]) if call_id in who and i in who else "This call",
                      "current": i == call_id, "channel": _channel(pre_by[i]["channel"]), "pre": pre_by[i]["probability"],
                      "post": post[i]["probability"] if i in post else None,
                      "paid": pre_by[i]["paid"] if pre_by[i]["outcome_known"] else None} for i in same]
    return PropensityDemo(
        available=True, calls=picker, examples=examples, headline=headline,
        current={"call_id": call_id, "label": label[call_id], "patient_label": pat(call_id), "patient_calls": patient_calls, "history": next(p["history"] for p in picker if p["call_id"] == call_id),
                 "patient": st.patient, "events": events, "call": call,
                 "pre": _score(pre_row), "post": _score(post_row),
                 "no_post_reason": None if post_row and post_row.get("scored") else
                 (post_row or {}).get("not_scored_reason") or ("The patient paid on the call, so there is no after-call score."
                                                              if (call["paid_on_call"] or 0) > 0 else "No after-call score for this call."),
                 "outcome": {"known": known, "paid": pre_row.get("paid") if known else None,
                             "first_payment_after_day": st.patient.get("first_payment_after_day") if known else None}})
