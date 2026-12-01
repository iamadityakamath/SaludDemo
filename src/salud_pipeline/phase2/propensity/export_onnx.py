"""Build the Salud deployment package (Phase 2/deploy/salud_propensity/): the final models as ONNX + scorecards.

    salud-propensity export-onnx

1. fits both final models with the package's own code (propensity_core.fit) on the synthetic training rows;
2. stops unless they reproduce the final notebook's committed synthetic-test predictions (< 1e-9);
3. writes models/{pre,post}_call.onnx, the scorecards and manifest.json;
4. verifies: ONNX vs LightGBM and scorecard vs LightGBM on the synthetic test rows, and ONNX on Salud's real calls vs the
   notebook's private real-call predictions (only the largest difference is printed);
5. writes templates/input_template.xlsx and examples/ (synthetic rows only: the package is committed).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ...paths import REPO_ROOT
from .final_model import NOTEBOOK_DIR, load_master, rows, train_test

DEPLOY = REPO_ROOT / "Phase 2" / "deploy" / "salud_propensity"
PRIVATE_REAL = REPO_ROOT / "Phase 2" / "reports" / "tasks" / "final_model"


def _core():
    sys.path.insert(0, str(DEPLOY))
    import propensity_core as core
    return core


def to_sheet(df: pd.DataFrame, target: str, core, label: bool = True) -> pd.DataFrame:
    """Master-file rows as the input workbook's columns (what Salud's SQL produces)."""
    out = pd.DataFrame({"patient_id": df["guarantor_id"].to_numpy(), "call_id": df["call_id"].to_numpy(),
                        "as_of": pd.to_datetime(df["as_of"]).dt.strftime("%Y-%m-%d %H:%M").to_numpy()})
    for c in core.HIST:
        out[c] = df[c].to_numpy(float)
    if target == "pre":
        out["channel"] = df["connection_type"].fillna("").to_numpy()
    else:
        for c in core.CALL_FLAGS:
            out[c] = df[c].astype(int).to_numpy()
    if label:
        out[core.LABEL[target]] = df[core.LABEL[target]].astype(int).to_numpy()
    return out


def export() -> dict:
    core = _core()
    m = load_master()
    train, test = train_test(m)
    real = m[(m.data_type == "real") & (m.label_usable == 1)]
    res = pd.read_csv(NOTEBOOK_DIR / "results.csv")
    models_dir = DEPLOY / "models"
    entries, checks = {}, {"data_fingerprint": m.attrs["fingerprint"]}
    sheets = {}
    for t in ("pre", "post"):
        tr, te = to_sheet(rows(train, t), t, core), to_sheet(rows(test, t), t, core)
        sheets[t] = (tr, te)
        fitted = core.fit(tr, t)
        X_te = core.model_matrix(te, t)
        p_lgbm = core.predict_lgbm(fitted, X_te)
        ref = pd.read_csv(NOTEBOOK_DIR / f"synthetic_predictions_{t}.csv").query("kind == 'synthetic_test'")
        if not (ref.call_id.to_numpy() == te.call_id.to_numpy()).all():
            raise RuntimeError(f"{t}: test rows are not in the notebook's order")
        d_nb = float(np.abs(ref.p.to_numpy() - p_lgbm).max())
        if d_nb > 1e-9:
            raise RuntimeError(f"{t}: the package's model does not reproduce the notebook (max diff {d_nb}); nothing written")
        fin = res[res.variant.str.startswith("FINAL") & (res.target == t)].iloc[0]
        entries[t] = core.save_package(fitted, models_dir, extra={
            "question": {"pre": "Before a call: chance of a patient payment from the call day to 30 days after",
                         "post": "After a call with no payment on it: chance of a patient payment from day 1 to 30 after the call"}[t],
            "trained_on": f"synthetic training rows tuned to Salud's data ({len(tr):,} calls, {tr.patient_id.nunique():,} patients)",
            "metrics": {"cv_auc": round(float(fin.cv_auc), 4), "synthetic_test_auc": round(float(fin.test_auc), 4),
                        "synthetic_test_auc_95ci": [round(float(fin.test_auc_lo), 4), round(float(fin.test_auc_hi), 4)],
                        "real_auc_fair": round(float(fin.real_auc), 4), "real_rule_auc": round(float(fin.real_rule_auc), 4),
                        "test_calibration_slope": round(float(fin.test_calib_slope), 3), "test_brier": round(float(fin.test_brier), 4)}})
        # verification of what was written
        import onnxruntime as ort
        sess = ort.InferenceSession(str(models_dir / entries[t]["onnx"]), providers=["CPUExecutionProvider"])
        card = json.loads((models_dir / entries[t]["scorecard"]).read_text())
        p_onnx = core.predict_onnx(sess, X_te)
        p_card, _ = core.points(card, X_te)
        checks[t] = {"package_vs_notebook_max_diff": d_nb, "onnx_vs_lightgbm_max_diff": float(np.abs(p_onnx - p_lgbm).max()),
                     "scorecard_vs_lightgbm_max_diff": float(np.abs(p_card - p_lgbm).max()), "synthetic_test_rows": int(len(te))}
        rp = PRIVATE_REAL / f"real_predictions_{t}.csv"
        if rp.exists():
            rr = rows(real, t).set_index("call_id")
            nb = pd.read_csv(rp).set_index("call_id")
            rs = to_sheet(rr.loc[nb.index].reset_index(), t, core, label=False)
            checks[t]["onnx_vs_notebook_real_calls_max_diff"] = float(np.abs(core.predict_onnx(sess, core.model_matrix(rs, t)) - nb.p.to_numpy()).max())
            checks[t]["real_calls_checked"] = int(len(nb))
        if checks[t]["onnx_vs_lightgbm_max_diff"] > 1e-5 or checks[t]["scorecard_vs_lightgbm_max_diff"] > 1e-9 \
                or checks[t].get("onnx_vs_notebook_real_calls_max_diff", 0) > 1e-5:
            raise RuntimeError(f"{t}: a verification failed: {checks[t]}")
    import lightgbm, onnx, onnxruntime, sklearn  # noqa: E401
    manifest = {"package": "salud-propensity", "version": core.VERSION, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "models": entries, "checks": checks,
                "libraries": {"lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__, "onnx": onnx.__version__,
                              "onnxruntime": onnxruntime.__version__},
                "score_scale": "score = 500 + points; 20 points double the odds of paying; probability = 1 / (1 + exp(-(score - 500) * ln2 / 20))",
                "privacy": "Trained on synthetic data only (no real patient rows); safe to share."}
    (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    _workbooks(core, sheets)
    return manifest


def _workbooks(core, sheets: dict) -> None:
    """The empty input template (with a data dictionary) and synthetic examples for scoring and training."""
    dic = pd.DataFrame([{"column": k, "meaning": v, "sheets": ", ".join(s for t, s in core.SHEET.items()
                                                                       if k in core.SHEET_COLUMNS[t] or k == core.LABEL[t])}
                        for k, v in core.DICTIONARY.items()])
    (DEPLOY / "templates").mkdir(parents=True, exist_ok=True); (DEPLOY / "examples").mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(DEPLOY / "templates" / "input_template.xlsx", engine="openpyxl") as xw:
        for t in ("pre", "post"):
            pd.DataFrame(columns=core.SHEET_COLUMNS[t]).to_excel(xw, sheet_name=core.SHEET[t], index=False)
        dic.to_excel(xw, sheet_name="data_dictionary", index=False)
    with pd.ExcelWriter(DEPLOY / "examples" / "example_input.xlsx", engine="openpyxl") as xw:
        for t in ("pre", "post"):
            te = sheets[t][1]
            te.sample(25, random_state=7)[core.SHEET_COLUMNS[t]].to_excel(xw, sheet_name=core.SHEET[t], index=False)
        dic.to_excel(xw, sheet_name="data_dictionary", index=False)
    with pd.ExcelWriter(DEPLOY / "examples" / "example_training.xlsx", engine="openpyxl") as xw:
        for t in ("pre", "post"):
            sheets[t][0].to_excel(xw, sheet_name=core.SHEET[t], index=False)
        dic.to_excel(xw, sheet_name="data_dictionary", index=False)
