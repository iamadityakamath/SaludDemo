"""Retrain the propensity models on Salud's own history and write a new models folder.

    python train.py --input training.xlsx --out models_salud_2027_01/
    python score.py --input my_inputs.xlsx --output my_scores.xlsx --models models_salud_2027_01/

The training workbook has the input sheets (`pre_call`, `post_call`) plus the outcome column (`paid_30d` on pre_call,
`paid_after_call_30d` on post_call), one row per past call whose 30 days have passed (README, step 6).

What it does, per model:
1. checks the sheet (same checks as score.py, plus the outcome column);
2. measures accuracy two ways: grouped 5-fold cross-validation (a patient's calls stay together) and a time check (train
   on the older 80% of calls, test on the newest 20%), each against the current models and the rule "paid before, most
   recent first";
3. fits on all rows with the same model design (monotone additive LightGBM, same settings) and writes the ONNX model,
   the scorecard and manifest.json, verified (ONNX vs LightGBM vs scorecard);
4. writes training_report.xlsx next to the models.
Replace the models in use only if the new ones are at least as good on the time check (README, step 7).

Needs: pip install -r requirements-train.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import propensity_core as core  # noqa: E402


def calibration_slope(y, p) -> float:
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    return float(LogisticRegression(C=1e6, max_iter=1000).fit(z, y).coef_[0][0])


def evaluate(df: pd.DataFrame, target: str, current: dict | None) -> tuple[dict, pd.DataFrame]:
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    y = df[core.LABEL[target]].astype(int).to_numpy()
    X = core.model_matrix(df, target)
    rule = core.rule_score(df)
    cur = core.predict_onnx(current["session"], X) if current else None
    folds = []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df["patient_id"].astype(str))):
        fitted = core.fit(df.iloc[tr], target)
        p = core.predict_lgbm(fitted, X[te])
        folds.append({"check": "cross-validation", "fold": k + 1, "rows": len(te), "pay_rate": y[te].mean(),
                      "auc_new_model": roc_auc_score(y[te], p), "auc_current_model": roc_auc_score(y[te], cur[te]) if cur is not None else np.nan,
                      "auc_rule": roc_auc_score(y[te], rule[te]), "brier_new_model": brier_score_loss(y[te], p)})
    order = np.argsort(pd.to_datetime(df["as_of"]).to_numpy(), kind="stable")
    cut = int(len(df) * 0.8)
    tr, te = order[:cut], order[cut:]
    fitted = core.fit(df.iloc[tr], target)
    p = core.predict_lgbm(fitted, X[te])
    time_check = {"check": "time (newest 20%)", "fold": 0, "rows": len(te), "pay_rate": y[te].mean(),
                  "auc_new_model": roc_auc_score(y[te], p), "auc_current_model": roc_auc_score(y[te], cur[te]) if cur is not None else np.nan,
                  "auc_rule": roc_auc_score(y[te], rule[te]), "brier_new_model": brier_score_loss(y[te], p),
                  "calibration_slope_new_model": calibration_slope(y[te], p)}
    rep = pd.DataFrame(folds + [time_check])
    cv = rep[rep.check == "cross-validation"]
    summary = {"rows": int(len(df)), "patients": int(df["patient_id"].nunique()), "pay_rate": round(float(y.mean()), 4),
               "cv_auc_new_model": round(float(cv.auc_new_model.mean()), 4), "cv_auc_se": round(float(cv.auc_new_model.std(ddof=1) / np.sqrt(len(cv))), 4),
               "cv_auc_current_model": round(float(cv.auc_current_model.mean()), 4) if cur is not None else None,
               "cv_auc_rule": round(float(cv.auc_rule.mean()), 4),
               "time_check_auc_new_model": round(time_check["auc_new_model"], 4),
               "time_check_auc_current_model": round(time_check["auc_current_model"], 4) if cur is not None else None,
               "time_check_auc_rule": round(time_check["auc_rule"], 4),
               "time_check_calibration_slope": round(time_check["calibration_slope_new_model"], 3)}
    return summary, rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="training workbook (input sheets + outcome columns)")
    ap.add_argument("--out", required=True, type=Path, help="new models folder to write")
    ap.add_argument("--current", type=Path, default=HERE / "models", help="models in use, for comparison (default: models/)")
    ap.add_argument("--min-patients", type=int, default=1000, help="refuse to train on fewer patients (default 1000)")
    ap.add_argument("--force", action="store_true", help="train even below --min-patients (results will be unreliable)")
    args = ap.parse_args(argv)
    if args.out.resolve() == args.current.resolve():
        sys.exit("Error: --out must be a new folder; never overwrite the models in use")
    current = core.load_package(args.current) if (args.current / "manifest.json").exists() else None
    book = pd.read_excel(args.input, sheet_name=None)
    entries, reports, summaries = {}, [], {}
    for t in ("pre", "post"):
        if core.SHEET[t] not in book:
            continue
        df, problems = core.check_inputs(book[core.SHEET[t]], t, need_label=True)
        for p in problems:
            print(f"  {core.SHEET[t]}: {p}")
        if any("missing columns" in p or "not numbers" in p or "must be 0 or 1" in p or "empty cell" in p for p in problems):
            sys.exit(f"Error: fix {core.SHEET[t]} first")
        df = df[df[core.LABEL[t]].notna()].reset_index(drop=True)
        n_pat = df["patient_id"].nunique()
        if n_pat < args.min_patients and not args.force:
            sys.exit(f"Error: {core.SHEET[t]} has {n_pat} patients; at least {args.min_patients} are needed (or --force)")
        print(f"{core.SHEET[t]}: {len(df):,} calls, {n_pat:,} patients, pay rate {df[core.LABEL[t]].mean():.2f} · evaluating …")
        summary, rep = evaluate(df, t, current["models"].get(t) if current else None)
        summaries[t] = summary
        reports.append(rep.assign(model=core.SHEET[t]))
        print("  " + ", ".join(f"{k} {v}" for k, v in summary.items()))
        fitted = core.fit(df, t)
        entries[t] = core.save_package(fitted, args.out, extra={"trained_on": f"{args.input.name}: {len(df):,} calls, {n_pat:,} patients",
                                                                  "metrics": summary})
        import onnxruntime as ort
        X = core.model_matrix(df, t)
        p_lgbm = core.predict_lgbm(fitted, X)
        p_onnx = core.predict_onnx(ort.InferenceSession(str(args.out / entries[t]["onnx"]), providers=["CPUExecutionProvider"]), X)
        p_card, _ = core.points(json.loads((args.out / entries[t]["scorecard"]).read_text()), X)
        d1, d2 = float(np.abs(p_onnx - p_lgbm).max()), float(np.abs(p_card - p_lgbm).max())
        entries[t]["checks"] = {"onnx_vs_lightgbm_max_diff": d1, "scorecard_vs_lightgbm_max_diff": d2}
        if d1 > 1e-5 or d2 > 1e-9:
            sys.exit(f"Error: {t} export check failed (ONNX {d1:.1e}, scorecard {d2:.1e}); the new folder is not usable")
    if not entries:
        sys.exit("Error: no pre_call or post_call sheet")
    import lightgbm, onnx, onnxruntime, sklearn  # noqa: E401
    manifest = {"package": "salud-propensity", "version": core.VERSION + "-retrained",
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": entries,
                "libraries": {"lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__, "onnx": onnx.__version__,
                              "onnxruntime": onnxruntime.__version__},
                "score_scale": "score = 500 + points; 20 points double the odds of paying",
                "privacy": "Trained on Salud's own patient data: keep this folder inside Salud."}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with pd.ExcelWriter(args.out / "training_report.xlsx", engine="openpyxl") as xw:
        pd.DataFrame([{"model": core.SHEET[t], **s} for t, s in summaries.items()]).to_excel(xw, sheet_name="summary", index=False)
        pd.concat(reports).to_excel(xw, sheet_name="folds", index=False)
    print(f"Wrote {args.out} (models, manifest.json, training_report.xlsx)")
    print("  The comparison with the current models is fair only on data they were not trained on (Salud's own history is;\n"
          "  examples/example_training.xlsx is their own training data, so there they look better than they are).")
    for t, s in summaries.items():
        verdict = ("better than or equal to the current model" if s["time_check_auc_current_model"] is None
                   or s["time_check_auc_new_model"] >= s["time_check_auc_current_model"] - 0.005 else "WORSE than the current model")
        print(f"  {core.SHEET[t]}: on the newest calls the new model is {verdict} "
              f"(AUC {s['time_check_auc_new_model']} vs current {s['time_check_auc_current_model']}, rule {s['time_check_auc_rule']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
