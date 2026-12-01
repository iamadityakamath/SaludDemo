"""Salud payment-propensity models: shared code for scoring (score.py) and retraining (train.py).

Two models, both a monotone additive LightGBM (every tree uses one input, so a score is exactly a sum of points):
  pre  — before a call: will the patient make a payment of their own from the call day to 30 days after?
  post — after a call that took no payment: will they pay in the 30 days after the call (day 1 to 30)?

Scoring needs only numpy, pandas, openpyxl and onnxruntime. Training also needs scikit-learn, lightgbm, onnx and
onnxmltools (imported only when training or exporting).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "1.0"
PDO = 20 / math.log(2)                     # 20 points double the odds of paying; 500 = even odds
HIST = ["n_payments_90d", "days_since_last_payment", "n_payments_365d", "paid_share_so_far", "last_payment_amount",
        "days_since_first_placement", "days_since_last_placement"]
CALL_FLAGS = ["action_payment_plan", "promised_to_pay", "spoke_with_agent"]
EXTRA_HIST = ["n_accounts", "n_hospital_accounts", "n_physician_accounts", "placement_balance", "balance_at_t",
              "days_since_last_discharge", "amount_paid_90d", "amount_paid_365d", "n_payments_ever", "amount_paid_ever",
              "n_insurance_payments_365d", "amount_insurance_365d", "n_adjustments_365d", "amount_adjustments_365d"]
# (extra history inputs: used only by the logistic-regression team model before the call; the SQL produces them)
CHANNEL_FLAGS = ["ch_inbound", "ch_campaign", "ch_manual"]
MODEL_INPUTS = {"pre": HIST + CHANNEL_FLAGS, "post": HIST + CALL_FLAGS}          # the order the models expect
SHEET_COLUMNS = {                                                                 # the columns of the input workbook
    "pre": ["patient_id", "call_id", "as_of"] + HIST + ["channel"],
    "post": ["patient_id", "call_id", "as_of"] + HIST + CALL_FLAGS,
}
LABEL = {"pre": "paid_30d", "post": "paid_after_call_30d"}
SHEET = {"pre": "pre_call", "post": "post_call"}
CHANNELS = {"Inbound Call": "ch_inbound", "Inbound Call, Returned Call": "ch_inbound",
            "Outbound Call, Campaign": "ch_campaign", "Outbound Call, Manual": "ch_manual",
            "Outbound Call, No Connection": None}       # a known channel the models treat as "other" (no flag)
PARAMS = dict(num_leaves=3, min_child_samples=60, n_estimators=2000, learning_rate=0.01, reg_lambda=5.0, subsample=0.8,
              subsample_freq=1, random_state=42, deterministic=True, force_row_wise=True)
UP = {"n_payments_90d", "n_payments_365d", "paid_share_so_far", "action_payment_plan", "promised_to_pay"}
DOWN = {"days_since_last_payment"}
REASON = {"days_since_last_payment": "Payment recency", "never_paid": "Payment recency",
          "n_payments_90d": "Payments in the last 90 days", "n_payments_365d": "Payments in the last year",
          "paid_share_so_far": "Share of the debt already paid", "last_payment_amount": "Size of the last payment",
          "days_since_first_placement": "Age of the debt", "days_since_last_placement": "Age of the newest account",
          "ch_inbound": "Call channel", "ch_campaign": "Call channel", "ch_manual": "Call channel",
          "action_payment_plan": "Payment plan set up on the call", "promised_to_pay": "Promised to pay on the call",
          "spoke_with_agent": "Reached an agent"}
TIERS = [(0.8, "A+"), (0.65, "A"), (0.5, "B"), (0.35, "C"), (0.2, "D"), (0.0, "E")]
DICTIONARY = {
    "patient_id": "The guarantor (salud_GuarantorId). Used to keep a patient's calls together when training.",
    "call_id": "The call (salud_gphpvcontacthistoryId), or empty when scoring a work list before any call.",
    "as_of": "The moment the patient is scored: the call's date and time, or the work list's date.",
    "n_payments_90d": "Patient payments posted in the 90 days before the as-of day (the as-of day itself not included).",
    "days_since_last_payment": "Days from the last patient payment's day to the as-of day. EMPTY if the patient never paid.",
    "n_payments_365d": "Patient payments posted in the 365 days before the as-of day.",
    "paid_share_so_far": "Patient payments since the first placement ÷ balance placed (accounts placed by the as-of day), capped at 1.",
    "last_payment_amount": "Total of the patient payments on the most recent payment day before the as-of day; 0 if never paid.",
    "days_since_first_placement": "Whole days from the earliest placement (date and time) to the as-of moment.",
    "days_since_last_placement": "Whole days from the most recent placement (date and time) to the as-of moment.",
    "channel": "How the call comes about: Inbound Call · Inbound Call, Returned Call · Outbound Call, Campaign · Outbound Call, Manual. For a work list, the planned channel.",
    "action_payment_plan": "1 if the call's actions include Set Up Payment Plan or Update Payment Plan, else 0.",
    "promised_to_pay": "1 if the call's collection result is Promised to Pay, else 0.",
    "spoke_with_agent": "1 if the call's disposition is Spoke with CSR, else 0.",
    "n_accounts": "Extra (team models). Accounts placed by the as-of day.",
    "n_hospital_accounts": "Extra. Hospital accounts placed by the as-of day.",
    "n_physician_accounts": "Extra. Physician accounts placed by the as-of day.",
    "placement_balance": "Extra. Balance placed on those accounts ($).",
    "balance_at_t": "Extra. Balance placed minus patient payments since the first placement, not below 0 ($).",
    "days_since_last_discharge": "Extra. Whole days from the latest discharge (by the as-of moment) to the as-of moment; empty if none.",
    "amount_paid_90d": "Extra. Patient payments ($) in the 90 days before the as-of day.",
    "amount_paid_365d": "Extra. Patient payments ($) in the 365 days before the as-of day.",
    "n_payments_ever": "Extra. Patient payments before the as-of day.",
    "amount_paid_ever": "Extra. Patient payments ($) before the as-of day.",
    "n_insurance_payments_365d": "Extra. Insurance payments in the 365 days before the as-of day.",
    "amount_insurance_365d": "Extra. Insurance payments ($) in the 365 days before the as-of day.",
    "n_adjustments_365d": "Extra. Adjustments in the 365 days before the as-of day.",
    "amount_adjustments_365d": "Extra. Adjustments ($, as positive amounts) in the 365 days before the as-of day.",
    "paid_30d": "Training only. 1 if a patient payment posted from the as-of day to 30 days after, else 0.",
    "paid_after_call_30d": "Training only. 1 if a patient payment posted from the day after the call to 30 days after, else 0.",
}


def tier(p: float) -> str:
    return next(t for lo, t in TIERS if p >= lo)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- the input sheet ----------
def check_inputs(df: pd.DataFrame, target: str, need_label: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Coerce the sheet's columns and list every problem (an empty list = ready to score)."""
    problems: list[str] = []
    need = SHEET_COLUMNS[target] + ([LABEL[target]] if need_label else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        return df, [f"missing columns: {', '.join(missing)}"]
    out = df.copy()
    for c in HIST + (CALL_FLAGS if target == "post" else []) + ([LABEL[target]] if need_label else []):
        raw = out[c]
        out[c] = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & (raw.astype(str).str.strip() != "") & out[c].isna()
        if bad.any():
            problems.append(f"{c}: {int(bad.sum())} value(s) are not numbers (rows {_rows(bad)})")
    for c in HIST:
        neg = out[c] < 0
        if neg.any():
            problems.append(f"{c}: {int(neg.sum())} negative value(s) (rows {_rows(neg)})")
    if (out["paid_share_so_far"] > 1).any():
        problems.append(f"paid_share_so_far: values above 1 (rows {_rows(out['paid_share_so_far'] > 1)}); it is capped at 1")
    for c in [c for c in HIST if c != "days_since_last_payment"]:
        if out[c].isna().any() and c not in ("paid_share_so_far",):
            problems.append(f"{c}: {int(out[c].isna().sum())} empty cell(s); only days_since_last_payment may be empty (never paid)")
    paid_never = out["days_since_last_payment"].isna() & ((out["n_payments_365d"] > 0) | (out["last_payment_amount"] > 0))
    if paid_never.any():
        problems.append(f"days_since_last_payment is empty but the patient has payments (rows {_rows(paid_never)})")
    if (out["n_payments_90d"] > out["n_payments_365d"]).any():
        problems.append(f"n_payments_90d is larger than n_payments_365d (rows {_rows(out['n_payments_90d'] > out['n_payments_365d'])})")
    if target == "pre":
        unknown = ~out["channel"].fillna("").astype(str).str.strip().isin(list(CHANNELS) + [""])
        if unknown.any():
            problems.append(f"channel: {int(unknown.sum())} unrecognised value(s), scored as 'other channel' (rows {_rows(unknown)})")
    else:
        for c in CALL_FLAGS:
            if (~out[c].isin([0, 1])).any():
                problems.append(f"{c}: must be 0 or 1 (rows {_rows(~out[c].isin([0, 1]))})")
    if need_label and (~out[LABEL[target]].isin([0, 1])).any():
        problems.append(f"{LABEL[target]}: must be 0 or 1 (rows {_rows(~out[LABEL[target]].isin([0, 1]))})")
    return out, problems


def _rows(mask: pd.Series) -> str:
    idx = [int(i) + 2 for i in np.flatnonzero(mask.to_numpy())[:8]]   # +2: Excel row numbers (header is row 1)
    return ", ".join(map(str, idx)) + (" …" if mask.sum() > 8 else "")


def model_matrix(df: pd.DataFrame, target: str) -> np.ndarray:
    """The raw model inputs in the models' order (days_since_last_payment NaN = never paid)."""
    X = df[HIST].astype(float).copy()
    if target == "pre":
        ch = df["channel"].fillna("").astype(str).str.strip().map(CHANNELS)
        for f in CHANNEL_FLAGS:
            X[f] = (ch == f).astype(float)
    else:
        for f in CALL_FLAGS:
            X[f] = df[f].astype(float)
    X["paid_share_so_far"] = X["paid_share_so_far"].clip(upper=1)
    return X[MODEL_INPUTS[target]].to_numpy(float)


def prepare(X: np.ndarray, fill: float) -> np.ndarray:
    """Never paid: days_since_last_payment gets `fill` and a never_paid flag column is added; other gaps -> 0."""
    X = np.array(X, float)
    j = HIST.index("days_since_last_payment")
    never = np.isnan(X[:, j]).astype(float)
    X[:, j] = np.where(np.isnan(X[:, j]), fill, X[:, j])
    X = np.where(np.isnan(X), 0.0, X)
    return np.column_stack([X, never])


def prepared_columns(target: str) -> list[str]:
    return MODEL_INPUTS[target] + ["never_paid"]


# ---------- training ----------
def monotone(target: str) -> list[int]:
    return [1 if c in UP else -1 if c in DOWN else 0 for c in prepared_columns(target)]


def fit(df: pd.DataFrame, target: str) -> dict:
    """Fit one model on rows with a label. Returns the fitted LightGBM classifier and the never-paid fill value."""
    import lightgbm as lgb
    X = model_matrix(df, target)
    fill = float(np.nanmax(X[:, HIST.index("days_since_last_payment")]) + 1)
    Xp = prepare(X, fill)
    k = Xp.shape[1]
    model = lgb.LGBMClassifier(interaction_constraints=[[i] for i in range(k)], monotone_constraints=monotone(target),
                               monotone_constraints_method="advanced", verbose=-1, n_jobs=4, **PARAMS)
    model.fit(Xp, df[LABEL[target]].astype(int).to_numpy())
    return {"target": target, "model": model, "fill": fill}


def predict_lgbm(fitted: dict, X: np.ndarray) -> np.ndarray:
    return fitted["model"].predict_proba(prepare(X, fitted["fill"]))[:, 1]


# ---------- export: ONNX (probability) and scorecard (points) ----------
def to_onnx(fitted: dict):
    """One ONNX graph: raw inputs (float32 [N, 10], NaN allowed) -> never-paid fill and flag -> LightGBM -> probability."""
    import onnx
    from onnx import TensorProto, helper
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    target, k = fitted["target"], len(MODEL_INPUTS[fitted["target"]])
    gbm = convert_lightgbm(fitted["model"], initial_types=[("prepared", FloatTensorType([None, k + 1]))], zipmap=False,
                           target_opset=15)
    j = HIST.index("days_since_last_payment")
    fill = np.zeros((1, k), np.float32); fill[0, j] = fitted["fill"]
    nodes = [
        helper.make_node("IsNaN", ["inputs"], ["isnan"]),
        helper.make_node("Where", ["isnan", "fill_values", "inputs"], ["filled"]),
        helper.make_node("Gather", ["isnan", "dslp_index"], ["never_bool"], axis=1),
        helper.make_node("Cast", ["never_bool"], ["never_paid"], to=TensorProto.FLOAT),
        helper.make_node("Concat", ["filled", "never_paid"], ["prepared"], axis=1),
    ]
    inits = [helper.make_tensor("fill_values", TensorProto.FLOAT, [1, k], fill.ravel().tolist()),
             helper.make_tensor("dslp_index", TensorProto.INT64, [1], [j])]
    g = gbm.graph
    prob_idx = helper.make_tensor("positive_class", TensorProto.INT64, [], [1])
    tail = [helper.make_node("Gather", [g.output[1].name, "positive_class"], ["probability"], axis=1)]
    graph = helper.make_graph(nodes + list(g.node) + tail, f"salud_propensity_{target}",
                              [helper.make_tensor_value_info("inputs", TensorProto.FLOAT, [None, k])],
                              [helper.make_tensor_value_info("probability", TensorProto.FLOAT, [None])],
                              initializer=inits + list(g.initializer) + [prob_idx])
    model = helper.make_model(graph, opset_imports=list(gbm.opset_import), producer_name="salud-propensity")
    model.ir_version = gbm.ir_version
    model.doc_string = (f"Salud payment propensity, {target}-call model v{VERSION}. Input 'inputs' float32 [N, {k}] in the order "
                        f"{MODEL_INPUTS[target]}; days_since_last_payment = NaN when the patient never paid. Output "
                        "'probability' [N]: chance of a patient payment in the 30-day window.")
    meta = model.metadata_props.add(); meta.key = "inputs"; meta.value = json.dumps(MODEL_INPUTS[target])
    onnx.checker.check_model(model)
    return model


def scorecard(fitted: dict) -> dict:
    """The additive model as a table: for each prepared input, the points for every value range (exact)."""
    model, target = fitted["model"], fitted["target"]
    cols = prepared_columns(target)
    trees = model.booster_.trees_to_dataframe()
    steps = {}
    for i, c in enumerate(cols):
        th = sorted({float(t) for t in trees.loc[trees["split_feature"] == f"Column_{i}", "threshold"].dropna()})
        reps = th + [(th[-1] + 1) if th else 0.0]
        grid = np.zeros((len(reps), len(cols))); grid[:, i] = reps
        contrib = model.predict(grid, pred_contrib=True)
        steps[c] = [{"upper": (th[n] if n < len(th) else None), "points": float(contrib[n, i] * PDO)} for n in range(len(reps))]
        base = float(contrib[0, -1])
    return {"target": target, "version": VERSION, "model_inputs": MODEL_INPUTS[target], "prepared_columns": cols,
            "never_paid_fill": fitted["fill"], "base_score": 500 + base * PDO, "points_double_odds": 20,
            "reason_of_column": {c: REASON[c] for c in cols}, "steps": steps,
            "tiers": [{"tier": t, "from_probability": lo} for lo, t in TIERS]}


def points(card: dict, X: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Score from the scorecard: probability and points per reason, from raw inputs."""
    Xp = prepare(X, card["never_paid_fill"])
    pts = np.zeros(Xp.shape)
    for i, c in enumerate(card["prepared_columns"]):
        steps = card["steps"][c]
        uppers = np.array([s["upper"] if s["upper"] is not None else np.inf for s in steps])
        vals = np.array([s["points"] for s in steps])
        pts[:, i] = vals[np.searchsorted(uppers, Xp[:, i], side="left")]
    by_col = pd.DataFrame(pts, columns=card["prepared_columns"])
    by_reason = by_col.T.groupby(lambda c: card["reason_of_column"][c], sort=False).sum().T
    score = card["base_score"] + pts.sum(axis=1)
    prob = 1 / (1 + np.exp(-(score - 500) / PDO))
    return prob, by_reason


def describe(reason: str, r: pd.Series) -> str:
    """The reason in plain words, with the patient's own value."""
    v = r.get
    plural = lambda n: "payment" if n == 1 else "payments"  # noqa: E731
    if reason == "Payment recency":
        d = v("days_since_last_payment")
        return "has never made a payment" if pd.isna(d) else f"last payment {d:.0f} days ago"
    if reason == "Call channel":
        ch = str(v("channel") or "").strip()
        return {"ch_inbound": "patient called in", "ch_campaign": "outbound campaign call",
                "ch_manual": "outbound manual call"}.get(CHANNELS.get(ch, ""), "other channel")
    words = {
        "Payments in the last 90 days": lambda: f"{v('n_payments_90d'):.0f} {plural(v('n_payments_90d'))} in the last 90 days",
        "Payments in the last year": lambda: f"{v('n_payments_365d'):.0f} {plural(v('n_payments_365d'))} in the last year",
        "Share of the debt already paid": lambda: f"{min(v('paid_share_so_far') or 0, 1):.0%} of the placed balance paid",
        "Size of the last payment": lambda: f"last payment ${v('last_payment_amount'):,.0f}",
        "Age of the debt": lambda: f"first account placed {v('days_since_first_placement'):.0f} days ago",
        "Age of the newest account": lambda: f"newest account placed {v('days_since_last_placement'):.0f} days ago",
        "Payment plan set up on the call": lambda: "payment plan set up on the call" if v("action_payment_plan") == 1 else "no payment plan set up",
        "Promised to pay on the call": lambda: "promised to pay" if v("promised_to_pay") == 1 else "no promise to pay",
        "Reached an agent": lambda: "reached an agent" if v("spoke_with_agent") == 1 else "did not reach an agent",
    }
    return words[reason]() if reason in words else reason


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """The benchmark with no model: patients who paid before first, most recent payers first."""
    d = pd.to_numeric(df["days_since_last_payment"], errors="coerce")
    return (d.notna().astype(float) * 100000 - d.fillna(0)).to_numpy()


def save_package(fitted: dict, out_dir: Path, extra: dict | None = None) -> dict:
    """Write <target>_call.onnx and <target>_call_scorecard.json; return their manifest entry."""
    import onnx
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t = fitted["target"]
    onnx_path, card_path = out_dir / f"{t}_call.onnx", out_dir / f"{t}_call_scorecard.json"
    onnx.save(to_onnx(fitted), onnx_path)
    card_path.write_text(json.dumps(scorecard(fitted), indent=1))
    return {"target": t, "onnx": onnx_path.name, "onnx_sha256": sha256(onnx_path), "scorecard": card_path.name,
            "scorecard_sha256": sha256(card_path), "inputs": MODEL_INPUTS[t], "never_paid_fill": fitted["fill"], **(extra or {})}


def load_package(models_dir: Path) -> dict:
    """The manifest, the ONNX sessions and the scorecards of a models folder (sha256 checked)."""
    import onnxruntime as ort
    models_dir = Path(models_dir)
    manifest = json.loads((models_dir / "manifest.json").read_text())
    out = {"manifest": manifest, "models": {}}
    for t, m in manifest["models"].items():
        for f, h in ((m["onnx"], m["onnx_sha256"]), (m["scorecard"], m["scorecard_sha256"])):
            if sha256(models_dir / f) != h:
                raise RuntimeError(f"{f} does not match its checksum in manifest.json: the file was changed or damaged")
        out["models"][t] = {"session": ort.InferenceSession(str(models_dir / m["onnx"]), providers=["CPUExecutionProvider"]),
                            "card": json.loads((models_dir / m["scorecard"]).read_text())}
    return out


def predict_onnx(session, X: np.ndarray) -> np.ndarray:
    return session.run(["probability"], {"inputs": np.asarray(X, np.float32)})[0].astype(float)


# ---------- the team families' models (comparison; probability only) ----------
TEAM_FAMILIES = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "other_models"]


def load_team(folder: Path, family: str) -> dict:
    """The team family's ONNX models in `folder` (manifest_team.json), sha256 checked. Returns {target: (session, entry)}."""
    import onnxruntime as ort
    folder = Path(folder)
    man = json.loads((folder / "manifest_team.json").read_text())
    out = {}
    for e in man["models"]:
        if e["family"] != family:
            continue
        if sha256(folder / e["onnx"]) != e["onnx_sha256"]:
            raise RuntimeError(f"{e['onnx']} does not match its checksum in manifest_team.json")
        out[e["target"]] = (ort.InferenceSession(str(folder / e["onnx"]), providers=["CPUExecutionProvider"]), e)
    return out


def team_matrix(df: pd.DataFrame, inputs: list[str]) -> np.ndarray:
    """The raw inputs a team model lists, in its order (days_since_last_payment NaN = never paid)."""
    missing = [c for c in inputs if c not in df.columns]
    if missing:
        raise ValueError(f"this model also needs the columns {missing} (see README, 'The team models')")
    return df[inputs].apply(pd.to_numeric, errors="coerce").to_numpy(float)
