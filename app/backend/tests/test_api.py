"""API checks with the store faked: shapes, validation, 404s. No database or LLM."""
import pytest
from fastapi.testclient import TestClient

from salud_app import db
from salud_app.main import app
from salud_app.phase1 import analysis, store


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(store, "analysis_list", lambda: [{"call_id": "synthetic/a.txt", "source": "synthetic", "file_id": "a.txt",
                        "added_by": None, "added_at": None, "analyzed": True, "scored": True, "end_label": "positive"}])
    monkeypatch.setattr(store, "transcript", lambda cid: "Agent: hi" if cid == "synthetic/a.txt" else None)
    monkeypatch.setattr(analysis, "llm_ready", lambda: True)
    monkeypatch.setattr(db, "ping", lambda: True)
    return TestClient(app)


def test_list_shape(client):
    d = client.get("/api/analyze/list").json()
    assert d["llm"] is True and d["website"] is False and len(d["items"]) == 7
    assert d["calls"][0]["status"] == "done"


def test_call_and_404(client):
    assert client.get("/api/call", params={"id": "synthetic/a.txt"}).json()["turns"][0]["speaker"] == "Agent"
    assert client.get("/api/call", params={"id": "nope"}).status_code == 404
    assert client.get("/api/result", params={"id": "nope"}).status_code == 404


def test_upload_validation(client, monkeypatch):
    added = []
    monkeypatch.setattr(store, "add_new_call", lambda t, by: added.append(t) or f"new/{len(added)}")
    monkeypatch.setattr(analysis, "analyze_in_background", lambda ids: None)
    assert client.post("/api/analyze/new", json={"transcripts": []}).status_code == 422
    assert client.post("/api/analyze/new", json={"transcripts": ["   "]}).status_code == 400
    assert client.post("/api/analyze/new", json={"transcripts": ["x" * 60_001]}).status_code == 400
    assert client.post("/api/analyze/new", json={"transcripts": ["a"] * 21}).status_code == 422
    assert client.post("/api/analyze/new", json={"transcripts": ["Agent: hi"]}).json() == {"ids": ["new/1"]}


def test_health(client):
    assert client.get("/api/health").json()["database"] is True


def test_propensity_scores(client, monkeypatch):
    from salud_app.repositories import phase2 as repo
    run = {"run_id": "final-x", "created_at": __import__("datetime").datetime(2026, 11, 30), "created_by": "t", "model": "m",
           "settings": {}, "checks": {}, "metrics": {"pre": {}, "post": {}, "counts": {}}}
    call = {"call_id": "c1", "target": "pre", "tcn_record_id": "T1", "call_at": None, "channel": "Inbound Call",
            "history": "never paid", "scored": True, "not_scored_reason": None, "probability": 0.4, "score": 490, "tier": "C",
            "points": {"Payment recency": -12.0}, "reasons_down": [{"reason": "Payment recency", "text": "has never made a payment", "points": -12}],
            "reasons_up": [], "outcome_known": True, "paid": False, "rule_score": 0.0}
    answers = iter([[run], [call]])
    monkeypatch.setattr(db, "fetch_all", lambda sql, params=(): next(answers))
    d = client.get("/api/phase2/scores").json()
    assert d["available"] is True and d["run"]["run_id"] == "final-x" and d["calls"][0]["tier"] == "C"


def test_propensity_scores_missing(client, monkeypatch):
    import psycopg

    def boom(sql, params=()):
        raise psycopg.errors.UndefinedTable("no table")
    monkeypatch.setattr(db, "fetch_all", boom)
    d = client.get("/api/phase2/scores").json()
    assert d["available"] is False and "score-real" in d["reason"]
    monkeypatch.setattr(db, "fetch_all", lambda sql, params=(): [])
    d = client.get("/api/phase2/scores").json()
    assert d["available"] is False and "No scoring run" in d["reason"]


def test_propensity_story(client, monkeypatch):
    from salud_app.repositories import phase2 as repo
    from salud_app.schemas import PropensityStory
    monkeypatch.setattr(repo, "call_story", lambda cid: None if cid == "nope" else PropensityStory(
        call={"at": None, "actions": []}, patient={"accounts": 1}, events=[{"day": -10, "kind": "patient_payment", "amount": 20.0}],
        scores={"pre": {"score": 520}, "post": None}))
    assert client.get("/api/phase2/story", params={"call_id": "nope"}).status_code == 404
    assert client.get("/api/phase2/story").status_code == 422
    d = client.get("/api/phase2/story", params={"call_id": "c1"}).json()
    assert d["patient"]["accounts"] == 1 and d["events"][0]["kind"] == "patient_payment" and d["scores"]["post"] is None


def test_propensity_demo(client, monkeypatch):
    from salud_app.repositories import phase2 as repo
    from salud_app.schemas import PropensityScores, PropensityStory

    def row(cid, target, prob, score, paid, points):
        return {"call_id": cid, "target": target, "tcn_record_id": "T-" + cid, "call_at": "2026-01-02T10:00:00", "channel": "Inbound Call",
                "history": "never paid", "scored": True, "not_scored_reason": None, "probability": prob, "score": score, "tier": "C",
                "points": points, "reasons_down": [], "reasons_up": [], "outcome_known": True, "paid": paid, "rule_score": 0.0}
    calls = [row("c1", "pre", 0.4, 490, True, {"Payment recency": {"points": -12.0, "text": "never paid"}}),
             row("c2", "pre", 0.6, 512, False, {"Payment recency": {"points": 5.0, "text": "paid recently"}}),
             row("c1", "post", 0.7, 525, True, {"Payment plan set up on the call": {"points": 30.0, "text": "yes"}})]
    auc = {"auc": 0.8, "low": 0.7, "high": 0.9}
    monkeypatch.setattr(repo, "propensity_scores", lambda: PropensityScores(available=True, run={"metrics": {
        "pre": {"model_auc": auc, "rule_auc": auc, "with_outcome": 2}}}, calls=calls))
    monkeypatch.setattr(repo, "call_story", lambda cid: PropensityStory(
        call={"at": "2026-01-02T10:00:00", "channel": "Inbound Call", "actions": ["Payment plan"], "ai_summary": "s"},
        patient={"accounts": 1, "first_payment_after_day": 3},
        events=[{"day": -10, "date": "2025-12-23", "kind": "patient_payment", "label": "Patient payment", "amount": 20.0}],
        scores={"pre": next(c for c in calls if c["call_id"] == cid and c["target"] == "pre"),
                "post": next((c for c in calls if c["call_id"] == cid and c["target"] == "post"), None)}))
    from salud_app.repositories import demo
    monkeypatch.setattr(demo, "_dashboard_id", lambda cid: "salud/" + cid + ".txt")
    import datetime as dt
    t0 = dt.datetime(2026, 1, 2, 10)
    monkeypatch.setattr(demo, "_patients", lambda ids: {"c1": ("G1", t0), "c2": ("G1", t0 + dt.timedelta(days=3))})
    d = client.get("/api/phase2/demo").json()
    assert d["available"] and [c["label"] for c in d["calls"]] == ["Call 1", "Call 2"] and d["calls"][1]["post"] == 0.7
    assert d["examples"][0] == {"call_id": "c2", "title": "A steady payer"}
    assert "2026-" not in str(d) and "T-c" not in str(d)          # no dates or record IDs leave the demo endpoint
    d = client.get("/api/phase2/demo", params={"call_id": "c1"}).json()["current"]
    assert d["pre"]["base"] == 502.0 and d["post"]["base"] == 495.0 and d["outcome"]["first_payment_after_day"] == 3
    assert d["call"]["channel_short"] == "Called in" and "date" not in d["events"][0] and d["call"]["dashboard_id"] == "salud/c1.txt"
    d = client.get("/api/phase2/demo", params={"call_id": "c2"}).json()["current"]
    assert d["post"] is None and d["no_post_reason"] and d["patient_label"] == "Patient 1"
    assert [(p["label"], p["when"], p["current"]) for p in d["patient_calls"]] == [("Call 2", "3 days before", False), ("Call 1", "This call", True)]
    assert "G1" not in str(client.get("/api/phase2/demo").json())   # patient IDs stay on the server
    assert client.get("/api/phase2/demo", params={"call_id": "nope"}).status_code == 404
