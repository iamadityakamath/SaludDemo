"""The final propensity model's helpers (no data file or database needed)."""
import numpy as np
import pandas as pd

from salud_pipeline.phase2.propensity import final_model as fm


def test_tiers_cover_every_probability():
    assert [fm.tier(p) for p in (0.95, 0.8, 0.7, 0.5, 0.4, 0.2, 0.05, 0.0)] == ["A+", "A+", "A", "B", "C", "D", "E", "E"]


def test_monotone_directions():
    m = fm.mono(fm.FEATURES["post"])
    feats = fm.FEATURES["post"] + ["never_paid"]
    assert m[feats.index("days_since_last_payment")] == -1
    assert m[feats.index("action_payment_plan")] == 1 and m[feats.index("n_payments_90d")] == 1
    assert m[feats.index("days_since_first_placement")] == 0 and m[-1] == 0


def test_prep_fills_never_paid_like_the_shared_code():
    X = pd.DataFrame({"days_since_last_payment": [10.0, np.nan, 40.0], "n_payments_90d": [1.0, np.nan, 0.0]})
    p = fm.Prep().fit(X)
    out = p.transform(X)
    assert list(out.columns) == ["days_since_last_payment", "n_payments_90d", "never_paid"]
    assert out.loc[1, "days_since_last_payment"] == 41.0 and out.loc[1, "never_paid"] == 1.0
    assert out.loc[1, "n_payments_90d"] == 0.0


def test_reason_words():
    r = pd.Series({"days_since_last_payment": np.nan, "n_payments_90d": 1.0, "n_payments_365d": 2.0, "ch_inbound": 0.0,
                   "ch_campaign": 1.0, "ch_manual": 0.0, "action_payment_plan": 1.0})
    assert fm.describe("Payment recency", r) == "has never made a payment"
    assert fm.describe("Payments in the last 90 days", r) == "1 payment in the last 90 days"
    assert fm.describe("Payments in the last year", r) == "2 payments in the last year"
    assert fm.describe("Call channel", r) == "outbound campaign call"
    assert fm.describe("Payment plan set up on the call", r) == "payment plan set up on the call"


def test_rule_puts_recent_payers_first():
    df = pd.DataFrame({"days_since_last_payment": [5.0, 200.0, np.nan]})
    s = fm.rule_scores(df)
    assert s[0] > s[1] > s[2]
