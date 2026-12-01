"""The final propensity models (Phase 2 final analysis), refitted to score Salud's real calls for the app.

    salud-propensity score-real --test       # Neon 'tests' branch (DATABASE_URL_TEST)
    salud-propensity score-real              # the team database
    salud-propensity score-real --dry-run    # fit, check and summarise; write nothing

The models and their data preparation are exactly those of `Phase 2/notebooks/final_model/final_model.ipynb`
(section 8): a monotone additive LightGBM (one input per tree) per target, trained on the synthetic training rows only
(real-data weight 0), so no real call is scored by a model that saw it. Before anything is written, the refit models
must reproduce the notebook's committed synthetic-test predictions (`synthetic_predictions_{pre,post}.csv`); if they
don't, the command stops. Scores are written to `phase2.score_runs` / `phase2.real_call_scores` (migration 011).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ...paths import REPO_ROOT

MIGRATIONS = [REPO_ROOT / "db" / "migrations" / n for n in ("011_phase2_real_scores.sql", "012_phase2_model_scores.sql")]
TEAM_DIRS = [REPO_ROOT / "Phase 2" / "deploy" / "salud_propensity" / "models" / "team",
             REPO_ROOT / "Phase 2" / "reports" / "models_private" / "team"]          # public, then private (gitignored)
FAMILIES = {"final": ("Final model", "Monotone additive LightGBM (final analysis)", "team"),
            "logistic_regression": ("Logistic regression", "", "Avni"), "decision_tree": ("Decision tree", "", "Aditya"),
            "random_forest": ("Random forest", "", "Ibrahim"), "gradient_boosting": ("Gradient boosting", "", "Ananya"),
            "other_models": ("kNN / neural network", "", "Rudrakshi")}
NOTEBOOK_DIR = REPO_ROOT / "Phase 2" / "notebooks" / "final_model"
FINGERPRINT = "acd75c39fe5bfa98"
SEED = 42
TARGET = {"pre": "paid_30d", "post": "paid_after_call_30d"}
BOOLS = ["label_usable", "post_call_row", "paid_30d", "paid_after_call_30d", "inbound", "spoke_with_agent",
         "collection_attempted", "promised_to_pay", "non_committal", "contested_or_refused", "pursued_insurance",
         "transferred", "action_shared_balance", "action_payment_plan", "action_financial_assistance",
         "action_statement_or_bill", "action_insurance", "asked_financial_assistance", "label_reliable",
         "window_complete"]
TIER12_PRE = ["n_payments_90d", "days_since_last_payment", "n_payments_365d", "paid_share_so_far", "last_payment_amount",
              "days_since_first_placement", "days_since_last_placement"]
CHANNEL = ["ch_inbound", "ch_campaign", "ch_manual"]
FEATURES = {"pre": TIER12_PRE + CHANNEL, "post": TIER12_PRE + ["action_payment_plan", "promised_to_pay", "spoke_with_agent"]}
GAM_BEST = dict(num_leaves=3, min_child_samples=60, n_estimators=2000, learning_rate=0.01)
UP = {"n_payments_90d", "n_payments_365d", "n_payments_ever", "amount_paid_90d", "amount_paid_365d", "amount_paid_ever",
      "paid_share_so_far", "action_payment_plan", "promised_to_pay"}
PDO = 20 / np.log(2)            # 20 points double the odds; 500 = even odds
REASON = {"days_since_last_payment": "Payment recency", "never_paid": "Payment recency",
          "n_payments_90d": "Payments in the last 90 days", "n_payments_365d": "Payments in the last year",
          "paid_share_so_far": "Share of the debt already paid", "last_payment_amount": "Size of the last payment",
          "days_since_first_placement": "Age of the debt", "days_since_last_placement": "Age of the newest account",
          "ch_inbound": "Call channel", "ch_campaign": "Call channel", "ch_manual": "Call channel",
          "action_payment_plan": "Payment plan set up on the call", "promised_to_pay": "Promised to pay on the call",
          "spoke_with_agent": "Reached an agent"}
TIERS = [(0.8, "A+"), (0.65, "A"), (0.5, "B"), (0.35, "C"), (0.2, "D"), (0.0, "E")]


def mono(feats: list[str]) -> list[int]:
    return [1 if c in UP else -1 if c == "days_since_last_payment" else 0 for c in feats + ["never_paid"]]


def tier(p: float) -> str:
    return next(t for lo, t in TIERS if p >= lo)


# ---------- data, exactly as the shared task code prepares it ----------
def load_master(path: Path | None = None) -> pd.DataFrame:
    path = path or next(p for p in (REPO_ROOT / "pre_training_data.xlsx", REPO_ROOT / "Phase 2" / "reports" / "pre_training_data.xlsx")
                        if p.exists())
    m = pd.read_excel(path)
    key = m.sort_values("call_id")[["call_id", "split", "paid_30d", "paid_after_call_30d"]].astype(str).agg("|".join, axis=1)
    fp = hashlib.sha256("\n".join(key).encode()).hexdigest()[:16]
    if fp != FINGERPRINT:
        raise RuntimeError(f"master file fingerprint {fp} is not the one the final model was built on ({FINGERPRINT})")
    for c in BOOLS:
        m[c] = m[c].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}).astype(float)
    num = sorted(set(FEATURES["pre"] + FEATURES["post"]) - set(CHANNEL) | {"n_payments_ever"})
    for c in num:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    conn = m["connection_type"].fillna("").astype(str)
    m["ch_inbound"] = conn.str.startswith("Inbound").astype(float)
    m["ch_campaign"] = conn.eq("Outbound Call, Campaign").astype(float)
    m["ch_manual"] = conn.eq("Outbound Call, Manual").astype(float)
    m.attrs["fingerprint"] = fp
    return m


def rows(df: pd.DataFrame, target: str) -> pd.DataFrame:
    return df[df.post_call_row == 1] if target == "post" else df


def train_test(m: pd.DataFrame):
    u = m[m.label_usable == 1]
    return u[(u.data_type == "synthetic") & (u.split == "train")], u[(u.data_type == "synthetic") & (u.split == "test")]


# ---------- the model, exactly as the notebook defines it ----------
class Prep:
    """The shared code's Prep(log=False): never-paid fill (train max + 1) and flag; other gaps -> 0."""
    def fit(self, X: pd.DataFrame):
        self.has_dslp_ = "days_since_last_payment" in X
        self.fill_ = (np.nanmax(X["days_since_last_payment"].to_numpy()) + 1) if self.has_dslp_ else None
        self.cols_ = list(X.columns) + (["never_paid"] if self.has_dslp_ else [])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        if self.has_dslp_:
            X["never_paid"] = X["days_since_last_payment"].isna().astype(float)
            X["days_since_last_payment"] = X["days_since_last_payment"].fillna(self.fill_)
        return X.fillna(0.0)[self.cols_]


class FinalModel:
    def __init__(self, target: str):
        self.target, self.feats = target, FEATURES[target]

    def fit(self, df: pd.DataFrame) -> "FinalModel":
        import lightgbm as lgb
        X = df[self.feats]
        self.prep = Prep().fit(X)
        Xp = np.asarray(self.prep.transform(X), float)
        k = Xp.shape[1]
        self.booster = lgb.LGBMClassifier(
            n_estimators=GAM_BEST["n_estimators"], learning_rate=GAM_BEST["learning_rate"], num_leaves=GAM_BEST["num_leaves"],
            min_child_samples=GAM_BEST["min_child_samples"], reg_lambda=5.0, subsample=0.8, subsample_freq=1,
            interaction_constraints=[[i] for i in range(k)], verbose=-1, random_state=SEED, n_jobs=4, deterministic=True,
            force_row_wise=True, monotone_constraints=mono(self.feats)[:k] + [0] * max(0, k - len(mono(self.feats))),
            monotone_constraints_method="advanced").fit(Xp, df[TARGET[self.target]].astype(int))
        return self

    def _x(self, df):
        return np.asarray(self.prep.transform(df[self.feats]), float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict_proba(self._x(df))[:, 1]

    def points(self, df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """Points per reason (exact: the model is additive) and the base score (the intercept)."""
        c = self.booster.predict(self._x(df), pred_contrib=True)
        pts = pd.DataFrame(c[:, :-1] * PDO, columns=self.prep.cols_, index=df.index)
        return pts.T.groupby(lambda f: REASON.get(f, f)).sum().T, 500 + float(c[0, -1]) * PDO


# ---------- reasons in words ----------
def describe(reason: str, r: pd.Series) -> str:
    v = r.get
    if reason == "Payment recency":
        d = v("days_since_last_payment")
        return "has never made a payment" if pd.isna(d) else f"last payment {d:.0f} days ago"
    if reason == "Call channel":
        return ("patient called in" if v("ch_inbound") == 1 else "outbound campaign call" if v("ch_campaign") == 1
                else "outbound manual call" if v("ch_manual") == 1 else "other channel")
    plural = lambda n: "payment" if n == 1 else "payments"  # noqa: E731
    words = {
        "Payments in the last 90 days": lambda: f"{v('n_payments_90d'):.0f} {plural(v('n_payments_90d'))} in the last 90 days",
        "Payments in the last year": lambda: f"{v('n_payments_365d'):.0f} {plural(v('n_payments_365d'))} in the last year",
        "Share of the debt already paid": lambda: f"{v('paid_share_so_far'):.0%} of the placed balance paid",
        "Size of the last payment": lambda: f"last payment ${v('last_payment_amount'):,.0f}",
        "Age of the debt": lambda: f"first account placed {v('days_since_first_placement'):.0f} days ago",
        "Age of the newest account": lambda: f"newest account placed {v('days_since_last_placement'):.0f} days ago",
        "Payment plan set up on the call": lambda: "payment plan set up on the call" if v("action_payment_plan") == 1 else "no payment plan set up",
        "Promised to pay on the call": lambda: "promised to pay" if v("promised_to_pay") == 1 else "no promise to pay",
        "Reached an agent": lambda: "reached an agent" if v("spoke_with_agent") == 1 else "did not reach an agent",
    }
    return words[reason]() if reason in words else reason


def rule_scores(df: pd.DataFrame) -> pd.Series:
    """The rule 'paid before, most recent first' (no model)."""
    paid = df["days_since_last_payment"].notna().astype(float)
    return paid * 100000 - df["days_since_last_payment"].fillna(0)


def boot_auc(y, s, groups, n=2000, seed=SEED):
    """AUC with a 95% interval from resampling whole patients."""
    from sklearn.metrics import roc_auc_score
    y, s, groups = np.asarray(y).astype(int), np.asarray(s, float), np.asarray(groups)
    rng = np.random.default_rng(seed); pats = np.unique(groups); idx = {p: np.where(groups == p)[0] for p in pats}; v = []
    for _ in range(n):
        i = np.concatenate([idx[p] for p in rng.choice(pats, len(pats))])
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], s[i]))
    return {"auc": float(roc_auc_score(y, s)), "low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5))}


# ---------- the whole run ----------
def score_real(master_path: Path | None = None) -> dict:
    """Fit both final models, check them against the notebook, score the real calls. Returns run + rows."""
    m = load_master(master_path)
    train, test = train_test(m)
    real = m[m.data_type == "real"].copy()
    checks = {"data_fingerprint": m.attrs["fingerprint"]}
    models, out_rows, metrics = {}, [], {"counts": {"real_calls": int(len(real)), "patients": int(real.guarantor_id.nunique())}}
    for t in ("pre", "post"):
        model = FinalModel(t).fit(rows(train, t))
        tt = rows(test, t)
        ref = pd.read_csv(NOTEBOOK_DIR / f"synthetic_predictions_{t}.csv").query("kind == 'synthetic_test'")
        p_test = model.predict(tt)
        same_ids = len(ref) == len(tt) and (ref.call_id.to_numpy() == tt.call_id.to_numpy()).all()
        max_diff = float(np.abs(ref.p.to_numpy() - p_test).max()) if same_ids else float("inf")
        checks[f"{t}_parity_max_abs_diff"] = max_diff
        if not same_ids or max_diff > 1e-9:
            raise RuntimeError(f"{t}-call model does not reproduce the notebook's test predictions (max diff {max_diff}); nothing written")
        models[t] = model

        # who can be scored: account data needed; post-call only when no payment was taken on the call
        rt = real.copy()
        eligible = rt.label_reliable == 1
        reason_no = np.where(~eligible, "no account data for this patient", None)
        if t == "post":
            paid_on_call = rt.post_call_row != 1
            reason_no = np.where(eligible & paid_on_call, "payment taken on the call", reason_no)
            eligible = eligible & ~paid_on_call
        sc = rt[eligible]
        prob = pd.Series(model.predict(sc), index=sc.index)
        pts, base = model.points(sc)
        rule = rule_scores(rt)
        for idx, r in rt.iterrows():
            known = bool(r.label_usable == 1)
            row = {"call_id": r.call_id, "target": t, "tcn_record_id": r.tcn_record_id if pd.notna(r.tcn_record_id) else None,
                   "call_at": pd.to_datetime(r.as_of).to_pydatetime() if pd.notna(r.as_of) else None,
                   "channel": r.connection_type if pd.notna(r.connection_type) else None,
                   "history": ("never paid" if pd.isna(r.days_since_last_payment) else f"last paid {r.days_since_last_payment:.0f} days ago"),
                   "scored": bool(idx in prob.index), "not_scored_reason": None if idx in prob.index else str(reason_no[rt.index.get_loc(idx)]),
                   "outcome_known": known, "paid": bool(r[TARGET[t]] == 1) if known and (t == "pre" or r.post_call_row == 1) else None,
                   "rule_score": float(rule[idx]), "probability": None, "score": None, "tier": None, "points": None,
                   "reasons_down": None, "reasons_up": None}
            if idx in prob.index:
                p = float(prob[idx]); g = pts.loc[idx]
                row.update(probability=p, score=int(round(base + g.sum())), tier=tier(p),
                           points={k: {"points": round(float(v), 1), "text": describe(k, r)} for k, v in g.items()},
                           reasons_down=[{"reason": k, "text": describe(k, r), "points": round(float(g[k]))} for k in g.sort_values().index[:3] if g[k] < -1],
                           reasons_up=[{"reason": k, "text": describe(k, r), "points": round(float(g[k]))} for k in g.sort_values(ascending=False).index[:3] if g[k] > 1])
            out_rows.append(row)

        # summary on the calls with a known outcome
        ev = pd.DataFrame([x for x in out_rows if x["target"] == t and x["scored"] and x["paid"] is not None])
        gids = real.set_index("call_id").loc[ev.call_id, "guarantor_id"].to_numpy()
        y = ev.paid.astype(int).to_numpy()
        thirds = pd.qcut(ev.probability.rank(method="first"), 3, labels=["bottom third", "middle third", "top third"])
        rthirds = pd.qcut(ev.rule_score.rank(method="first"), 3, labels=["bottom third", "middle third", "top third"])
        res = pd.read_csv(NOTEBOOK_DIR / "results.csv")
        fin = res[res.variant.str.startswith("FINAL") & (res.target == t)].iloc[0]
        metrics[t] = {
            "scored": int(sum(1 for x in out_rows if x["target"] == t and x["scored"])),
            "not_scored": int(sum(1 for x in out_rows if x["target"] == t and not x["scored"])),
            "with_outcome": int(len(ev)), "pay_rate": float(y.mean()),
            "model_auc": boot_auc(y, ev.probability, gids), "rule_auc": boot_auc(y, ev.rule_score, gids),
            "fair_real_auc_notebook": float(fin.real_auc), "synthetic_test_auc": float(fin.test_auc),
            "synthetic_test_ci": [float(fin.test_auc_lo), float(fin.test_auc_hi)],
            "by_third": [{"group": g, "calls": int((thirds == g).sum()), "model_pay_rate": float(y[(thirds == g).to_numpy()].mean()),
                          "rule_pay_rate": float(y[(rthirds == g).to_numpy()].mean())} for g in ["top third", "middle third", "bottom third"]],
            "by_tier": [{"tier": k, "calls": int(len(gg)), "mean_probability": float(gg.probability.mean()), "pay_rate": float(gg.paid.mean())}
                        for k, gg in ev.groupby("tier", sort=False)],
            "by_channel": [{"channel": k, "calls": int(len(gg)), "mean_probability": float(gg.probability.mean()), "pay_rate": float(gg.paid.mean())}
                           for k, gg in ev.groupby("channel")],
            "mean_probability": float(ev.probability.mean()),
        }
        order = {"A+": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
        metrics[t]["by_tier"].sort(key=lambda d: order[d["tier"]])
    settings = {"features": FEATURES, "hyperparameters": GAM_BEST, "monotone_up": sorted(UP), "monotone_down": ["days_since_last_payment"],
                "points": "score = 500 + 20/ln2 x log-odds contributions; 20 points double the odds", "real_weight": 0,
                "trained_on": "synthetic train split only", "tiers": {t: lo for lo, t in TIERS}}
    model_rows, metrics["models"] = score_all_models(m, out_rows)
    run_id = datetime.now(timezone.utc).strftime("final-%Y%m%dT%H%M%SZ")
    return {"run_id": run_id, "model": "Monotone additive LightGBM (final analysis)", "settings": settings, "checks": checks,
            "metrics": metrics, "rows": out_rows, "model_rows": model_rows}


def apply_migration(conn) -> list[str]:
    """Apply this feature's migrations (011, 012) if missing; never another pending migration."""
    conn.execute("CREATE TABLE IF NOT EXISTS public.schema_migrations (name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
    applied = []
    for mig in MIGRATIONS:
        if conn.execute("SELECT 1 FROM public.schema_migrations WHERE name = %s", (mig.name,)).fetchone():
            continue
        conn.execute(mig.read_text())
        conn.execute("INSERT INTO public.schema_migrations (name) VALUES (%s)", (mig.name,))
        applied.append(mig.name)
    return applied


def score_all_models(m: pd.DataFrame, final_rows: list[dict]) -> tuple[list[dict], dict]:
    """Score the real calls with every model: the final models (their scores from final_rows) and each team family's ONNX
    model found in TEAM_DIRS. Returns per-call rows and a per-model summary per target. The summary's fair real AUC comes
    from each notebook's own `real_eval` (no real call scored by a model trained on it); the AUC over all calls here is
    in-sample for models trained with real calls (flagged)."""
    import onnxruntime as ort
    real = m[m.data_type == "real"].set_index("call_id")
    out_rows, summary = [], {"pre": [], "post": []}
    nb_dir = REPO_ROOT / "Phase 2" / "notebooks"
    entries = {}
    for d in TEAM_DIRS:
        if (d / "manifest_team.json").exists():
            for e in json.loads((d / "manifest_team.json").read_text())["models"]:
                entries[(e["family"], e["target"])] = (d, e)
    for t in ("pre", "post"):
        fr = {r["call_id"]: r for r in final_rows if r["target"] == t and r["scored"]}
        ids = list(fr)                                        # the same calls for every model
        X = real.loc[ids]
        known = [i for i in ids if fr[i]["paid"] is not None]
        y = np.array([int(fr[i]["paid"]) for i in known])
        g = real.loc[known, "guarantor_id"].to_numpy()
        rule = rule_scores(real.loc[known]).to_numpy()
        models = [("final", None, {"model": FAMILIES["final"][1], "real_data_weight": 0})] + \
                 [(f, *entries[(f, t)]) for f in FAMILIES if f != "final" and (f, t) in entries]
        for fam, folder, e in models:
            if fam == "final":
                p = np.array([fr[i]["probability"] for i in ids])
                res = pd.read_csv(NOTEBOOK_DIR / "results.csv")
            else:
                sess = ort.InferenceSession(str(folder / e["onnx"]), providers=["CPUExecutionProvider"])
                feats = e["inputs"]
                Xm = X[feats].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
                p = sess.run(["probability"], {"inputs": Xm})[0].astype(float)
                res = pd.read_csv(nb_dir / fam / "results.csv")
            fin = res[res.variant.astype(str).str.startswith("FINAL") & (res.target == t)].iloc[0]
            pk = pd.Series(p, index=ids).loc[known].to_numpy()
            thirds = pd.qcut(pd.Series(pk).rank(method="first"), 3, labels=["bottom", "middle", "top"]).to_numpy()
            for i, v in zip(ids, p):
                out_rows.append({"call_id": i, "target": t, "model": fam, "probability": float(v), "tier": tier(float(v))})
            name, _, owner = FAMILIES[fam]
            summary[t].append({
                "model": fam, "name": name, "owner": owner, "description": e["model"],
                "trained_with_real_calls": bool(e.get("real_data_weight", 0) > 0), "real_data_weight": e.get("real_data_weight", 0),
                "fair_real_auc": float(fin.real_auc), "fair_real_auc_fold_sd": float(fin.real_auc_folds_sd),
                "synthetic_test_auc": float(fin.test_auc), "synthetic_test_ci": [float(fin.test_auc_lo), float(fin.test_auc_hi)],
                "test_brier": float(fin.test_brier), "test_calib_slope": float(fin.test_calib_slope),
                "real_auc_all_calls": boot_auc(y, pk, g), "real_brier_all_calls": float(np.mean((pk - y) ** 2)),
                "mean_probability": float(pk.mean()), "pay_rate": float(y.mean()),
                "top_third_pay_rate": float(y[thirds == "top"].mean()), "bottom_third_pay_rate": float(y[thirds == "bottom"].mean()),
                "explains_scores": fam == "final", "calls": len(ids), "calls_with_outcome": len(known)})
        summary[t].append({"model": "rule", "name": "Rule: paid before, most recent first", "owner": "", "description": "No model",
                           "trained_with_real_calls": False, "fair_real_auc": float(fin.real_rule_auc),
                           "synthetic_test_auc": float(fin.test_rule_auc), "real_auc_all_calls": boot_auc(y, rule, g)})
    return out_rows, summary


def write(url: str, run: dict, created_by: str | None = None) -> dict:
    """One transaction: the migration if missing, the run (made current) and its rows."""
    import psycopg
    from psycopg.types.json import Jsonb

    cols = ["run_id", "call_id", "target", "tcn_record_id", "call_at", "channel", "history", "scored", "not_scored_reason",
            "probability", "score", "tier", "points", "reasons_down", "reasons_up", "outcome_known", "paid", "rule_score"]
    with psycopg.connect(url) as conn:
        applied = apply_migration(conn)
        conn.execute("UPDATE phase2.score_runs SET is_current = false WHERE is_current")
        conn.execute("INSERT INTO phase2.score_runs (run_id, created_by, model, settings, checks, metrics, is_current) "
                     "VALUES (%s, %s, %s, %s, %s, %s, true)",
                     (run["run_id"], created_by, run["model"], Jsonb(run["settings"]), Jsonb(run["checks"]), Jsonb(run["metrics"])))
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO phase2.real_call_scores ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})",
                [[run["run_id"]] + [Jsonb(r[c]) if c in ("points", "reasons_down", "reasons_up") and r[c] is not None else r[c]
                                    for c in cols[1:]] for r in run["rows"]])
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO phase2.real_call_model_scores (run_id, call_id, target, model, probability, tier) "
                            "VALUES (%s, %s, %s, %s, %s, %s)",
                            [(run["run_id"], r["call_id"], r["target"], r["model"], r["probability"], r["tier"]) for r in run["model_rows"]])
        n = conn.execute("SELECT target, count(*), count(*) FILTER (WHERE scored) FROM phase2.real_call_scores "
                         "WHERE run_id = %s GROUP BY 1 ORDER BY 1", (run["run_id"],)).fetchall()
    return {"migrations_applied": applied, "rows": {t: {"calls": c, "scored": s} for t, c, s in n},
            "model_rows": len(run["model_rows"])}


def summary_text(run: dict) -> str:
    lines = [f"run {run['run_id']} · data {run['checks']['data_fingerprint']} · parity pre {run['checks']['pre_parity_max_abs_diff']:.1e}, "
             f"post {run['checks']['post_parity_max_abs_diff']:.1e} (must be < 1e-9)"]
    for t in ("pre", "post"):
        x = run["metrics"][t]
        lines.append(f"{t}-call: {x['scored']} scored, {x['not_scored']} not scored; {x['with_outcome']} with a known outcome "
                     f"(pay rate {x['pay_rate']:.2f}). Model AUC {x['model_auc']['auc']:.3f} ({x['model_auc']['low']:.2f}-{x['model_auc']['high']:.2f}) "
                     f"vs rule {x['rule_auc']['auc']:.3f} ({x['rule_auc']['low']:.2f}-{x['rule_auc']['high']:.2f}); "
                     f"top third pays {x['by_third'][0]['model_pay_rate']:.0%}, bottom third {x['by_third'][2]['model_pay_rate']:.0%}")
    for t in ("pre", "post"):
        for s in run["metrics"]["models"][t]:
            flag = " (trained with these calls: all-calls AUC is in-sample)" if s.get("trained_with_real_calls") else ""
            lines.append(f"  {t} {s['name']:38s} fair real AUC {s['fair_real_auc']:.3f} · all calls {s['real_auc_all_calls']['auc']:.3f} · "
                         f"synthetic test {s['synthetic_test_auc']:.3f}{flag}")
    return "\n".join(lines)
