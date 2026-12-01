"""Score Salud patients with the propensity models.

    python score.py --input my_inputs.xlsx --output my_scores.xlsx
    python score.py --input my_inputs.xlsx --output my_scores.xlsx --models models_retrained/
    python score.py --input my_inputs.xlsx --output gb_scores.xlsx --model gradient_boosting      # a team model (comparison)

The input workbook has a sheet `pre_call` (before a call: who to call first) and/or a sheet `post_call` (after a call with
no payment taken: follow-up priority), with the columns of templates/input_template.xlsx (see its data_dictionary sheet).
The output workbook has, for every row: the chance of a patient payment within the 30-day window, the score (500 = even
odds, 20 points double the odds), the band (A+ to E), the reasons that lower and raise the score with their points, and
the points of every reason. Rows are sorted from the most to the least likely to pay.

Needs only: numpy, pandas, openpyxl, onnxruntime (pip install -r requirements-score.txt).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import propensity_core as core  # noqa: E402


def score_sheet(df: pd.DataFrame, target: str, pkg: dict) -> tuple[pd.DataFrame, list[str]]:
    clean, problems = core.check_inputs(df, target)
    hard = [p for p in problems if p.startswith("missing columns") or "not numbers" in p or "negative" in p or "empty cell" in p
            or "must be 0 or 1" in p]
    if hard:
        return pd.DataFrame(), problems
    m = pkg["models"][target]
    X = core.model_matrix(clean, target)
    p_onnx = core.predict_onnx(m["session"], X)
    p_card, pts = core.points(m["card"], X)
    if np.abs(p_onnx - p_card).max() > 1e-4:          # the two must agree: a mismatch means damaged files
        raise RuntimeError(f"{target}: the ONNX model and its scorecard disagree (max {np.abs(p_onnx - p_card).max():.2e})")
    out = clean[core.SHEET_COLUMNS[target]].copy()
    out.insert(3, "chance_of_paying", np.round(p_onnx, 4))
    out.insert(4, "score", np.round(m["card"]["base_score"] + pts.sum(axis=1).to_numpy()).astype(int))
    out.insert(5, "band", [core.tier(p) for p in p_onnx])
    down, up = [], []
    for i in range(len(clean)):
        r, row_pts = clean.iloc[i], pts.iloc[i]
        order = row_pts.sort_values()
        down.append("; ".join(f"{core.describe(k, r)} ({row_pts[k]:+.0f})" for k in order.index[:3] if row_pts[k] < -1))
        up.append("; ".join(f"{core.describe(k, r)} ({row_pts[k]:+.0f})" for k in order.index[::-1][:3] if row_pts[k] > 1))
    out.insert(6, "lowers_the_score", down)
    out.insert(7, "raises_the_score", up)
    for k in pts.columns:
        out["points: " + k] = pts[k].round(1).to_numpy()
    out = out.sort_values("chance_of_paying", ascending=False, kind="stable")
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out, problems


def score_team_sheet(df: pd.DataFrame, target: str, session, entry: dict) -> tuple[pd.DataFrame, list[str]]:
    """A team family's model: probability and band only (the reasons come from the final models)."""
    clean, problems = core.check_inputs(df, target)
    if any(p.startswith("missing columns") or "not numbers" in p or "negative" in p for p in problems):
        return pd.DataFrame(), problems
    try:
        X = core.team_matrix(clean, entry["inputs"])
    except ValueError as e:
        return pd.DataFrame(), problems + [str(e)]
    p = core.predict_onnx(session, X)
    out = clean[["patient_id", "call_id", "as_of"]].copy()
    out["chance_of_paying"] = np.round(p, 4)
    out["band"] = [core.tier(v) for v in p]
    out["model"] = f"{entry['family']}: {entry['model']}"
    for c in entry["inputs"]:
        out[c] = clean[c].to_numpy()
    out = out.sort_values("chance_of_paying", ascending=False, kind="stable")
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="workbook with a pre_call and/or post_call sheet")
    ap.add_argument("--output", required=True, type=Path, help="workbook to write the scores to")
    ap.add_argument("--models", type=Path, default=HERE / "models", help="models folder (default: models/)")
    ap.add_argument("--model", default="final", choices=["final"] + core.TEAM_FAMILIES,
                    help="final (default: scores, bands and reasons) or a team family's model for comparison (probability only)")
    ap.add_argument("--team-models", type=Path, default=HERE / "models" / "team",
                    help="folder of the team models (default: models/team/; the models trained with real calls are delivered separately)")
    args = ap.parse_args(argv)
    team = core.load_team(args.team_models, args.model) if args.model != "final" else None
    if team is not None and not team:
        sys.exit(f"Error: no {args.model} models in {args.team_models} (models trained with real calls are delivered separately)")
    pkg = core.load_package(args.models)
    book = pd.read_excel(args.input, sheet_name=None)
    found = {t: book[core.SHEET[t]] for t in ("pre", "post") if core.SHEET[t] in book}
    if not found:
        sys.exit(f"Error: {args.input} has no 'pre_call' or 'post_call' sheet")
    results, notes, failed = {}, [], False
    for t, df in found.items():
        if team is not None and t not in team:
            print(f"  {core.SHEET[t]}: no {args.model} {t}-call model in {args.team_models}; skipped")
            continue
        out, problems = score_team_sheet(df, t, *team[t]) if team is not None else score_sheet(df, t, pkg)
        for p in problems:
            notes.append({"sheet": core.SHEET[t], "problem": p})
            print(f"  {core.SHEET[t]}: {p}")
        if out.empty and len(df):
            failed = True
            print(f"  {core.SHEET[t]}: NOT scored; fix the problems above and run again")
            continue
        results[t] = out
        print(f"{core.SHEET[t]}: scored {len(out):,} rows · bands " +
              ", ".join(f"{b} {n}" for b, n in out["band"].value_counts().reindex([t for _, t in core.TIERS]).fillna(0).astype(int).items()))
    man = pkg["manifest"]
    about = pd.DataFrame([
        {"item": "Package version", "value": man["version"]},
        {"item": "Models", "value": ", ".join(f"{t}: {m['onnx']}" for t, m in man["models"].items()) if team is None
         else ", ".join(f"{t}: {e['onnx']} ({e['model']})" for t, (_, e) in team.items())},
        {"item": "chance_of_paying", "value": "Probability of a patient payment in the 30-day window (pre_call: call day to 30 days after; post_call: day 1 to 30 after the call)"},
        {"item": "score", "value": "500 + points; 500 = even odds; 20 points double the odds of paying"},
        {"item": "band", "value": "A+ 80%+ · A 65-80% · B 50-65% · C 35-50% · D 20-35% · E under 20%"},
        {"item": "points: …", "value": "Each reason's exact points (the model is additive, so they add up to the score)"},
        {"item": "Caution", "value": "Trained on synthetic data tuned to Salud's; confirm on Salud's own outcomes (README, step 6)."},
    ])
    with pd.ExcelWriter(args.output, engine="openpyxl") as xw:
        for t, out in results.items():
            out.to_excel(xw, sheet_name=f"{core.SHEET[t]}_scores", index=False)
        about.to_excel(xw, sheet_name="about", index=False)
        if notes:
            pd.DataFrame(notes).to_excel(xw, sheet_name="input_problems", index=False)
    print(f"Wrote {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
