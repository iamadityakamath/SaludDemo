"""The Salud deployment package (Phase 2/deploy/salud_propensity): models load, inputs are checked, ONNX and the
points tables agree, the example scores. Synthetic data only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PKG = Path(__file__).resolve().parents[1] / "Phase 2" / "deploy" / "salud_propensity"
sys.path.insert(0, str(PKG))
core = pytest.importorskip("propensity_core")
pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def pkg():
    return core.load_package(PKG / "models")


@pytest.fixture(scope="module")
def example():
    return pd.read_excel(PKG / "examples" / "example_input.xlsx", sheet_name=None)


def test_manifest_and_checks(pkg):
    m = pkg["manifest"]
    assert set(m["models"]) == {"pre", "post"}
    for t in ("pre", "post"):
        c = m["checks"][t]
        assert c["package_vs_notebook_max_diff"] < 1e-9 and c["onnx_vs_lightgbm_max_diff"] < 1e-5 and c["scorecard_vs_lightgbm_max_diff"] < 1e-9


@pytest.mark.parametrize("t", ["pre", "post"])
def test_onnx_and_scorecard_agree_on_the_example(pkg, example, t):
    df, problems = core.check_inputs(example[core.SHEET[t]], t)
    assert problems == []
    X = core.model_matrix(df, t)
    p_onnx = core.predict_onnx(pkg["models"][t]["session"], X)
    p_card, pts = core.points(pkg["models"][t]["card"], X)
    assert np.abs(p_onnx - p_card).max() < 1e-5
    assert ((p_onnx > 0) & (p_onnx < 1)).all() and len(pts.columns) >= 6


def test_input_checks_catch_problems():
    df = pd.DataFrame([{"patient_id": "p", "call_id": "c", "as_of": "2026-07-01", "n_payments_90d": 3, "days_since_last_payment": None,
                        "n_payments_365d": 1, "paid_share_so_far": 0.2, "last_payment_amount": "N/A", "days_since_first_placement": 30,
                        "days_since_last_placement": -2, "channel": "Fax"}])
    _, problems = core.check_inputs(df, "pre")
    text = " | ".join(problems)
    assert "last_payment_amount" in text and "not numbers" in text
    assert "negative" in text and "n_payments_90d is larger" in text and "unrecognised" in text


def test_never_paid_is_blank_not_zero(pkg):
    base = {"n_payments_90d": 0, "n_payments_365d": 0, "paid_share_so_far": 0, "last_payment_amount": 0,
            "days_since_first_placement": 40, "days_since_last_placement": 20, "channel": "Outbound Call, Campaign"}
    never = pd.DataFrame([{**base, "days_since_last_payment": np.nan}])
    paid_today = pd.DataFrame([{**base, "days_since_last_payment": 0}])
    s = pkg["models"]["pre"]["session"]
    assert core.predict_onnx(s, core.model_matrix(never, "pre"))[0] < core.predict_onnx(s, core.model_matrix(paid_today, "pre"))[0]


def test_score_script_end_to_end(tmp_path):
    sys.path.insert(0, str(PKG))
    import score
    out = tmp_path / "scores.xlsx"
    assert score.main(["--input", str(PKG / "examples" / "example_input.xlsx"), "--output", str(out)]) == 0
    book = pd.read_excel(out, sheet_name=None)
    s = book["pre_call_scores"]
    assert list(s["rank"]) == list(range(1, len(s) + 1)) and s["chance_of_paying"].is_monotonic_decreasing
    assert s["band"].isin(["A+", "A", "B", "C", "D", "E"]).all()


@pytest.mark.parametrize("family", ["logistic_regression", "decision_tree", "gradient_boosting", "other_models"])
def test_team_models_score_the_example(family, example):
    team = core.load_team(PKG / "models" / "team", family)
    assert team, family
    for t, (session, entry) in team.items():
        assert entry["real_data_weight"] == 0          # only synthetic-only models are in the committed package
        df, _ = core.check_inputs(example[core.SHEET[t]], t)
        p = core.predict_onnx(session, core.team_matrix(df, entry["inputs"]))
        assert len(p) == len(df) and ((p >= 0) & (p <= 1)).all()


def test_no_model_trained_with_real_calls_is_committed():
    import json
    man = json.loads((PKG / "models" / "team" / "manifest_team.json").read_text())
    assert all(e["real_data_weight"] == 0 for e in man["models"])
    assert not any("random_forest" in p.name for p in (PKG / "models" / "team").glob("*.onnx"))


def test_team_refits_are_exact_except_documented_forests():
    import json
    man = json.loads((PKG / "models" / "team" / "manifest_team.json").read_text())
    for e in man["models"]:
        assert e["refit_vs_notebook_max_diff"] < 1e-9, e["family"]       # the public ones are all bit-exact refits
        assert e["synthetic_test_auc_onnx"] > 0.69


def test_make_workbook_keeps_extra_history_columns(tmp_path):
    import make_workbook
    row = {"patient_id": "p1", "call_id": "c1", "as_of": "2026-07-01 10:00", "n_payments_90d": 1, "days_since_last_payment": 20,
           "n_payments_365d": 2, "paid_share_so_far": 0.1, "last_payment_amount": 30, "days_since_first_placement": 100,
           "days_since_last_placement": 40, "channel": "Inbound Call", "action_payment_plan": 0, "promised_to_pay": 1,
           "spoke_with_agent": 1, "payment_taken_on_call": 0, "has_account_data": 1, "outcome_known": 1, "paid_30d": 1,
           "paid_after_call_30d": 1, **{c: 1 for c in core.EXTRA_HIST}}
    src, out = tmp_path / "extract.csv", tmp_path / "inputs.xlsx"
    pd.DataFrame([row, {**row, "call_id": "c2", "has_account_data": 0}]).to_csv(src, index=False)
    assert make_workbook.main(["--extract", str(src), "--out", str(out)]) == 0
    book = pd.read_excel(out, sheet_name=None)
    assert len(book["pre_call"]) == 1 and set(core.EXTRA_HIST) <= set(book["pre_call"].columns)
