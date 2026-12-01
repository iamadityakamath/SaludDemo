"""Payment propensity, Step 1: the modeling files.

    salud-propensity build                 # real snapshots -> Phase 2/reports/propensity_dataset.xlsx (test data),
                                           # synthetic -> Phase 2/reports/synthetic_snapshots_salud.csv (one row per
                                           #   call: post-call training) and synthetic_fixed_date_salud.csv (one row
                                           #   per patient on 2026-04-01: pre-call training). --world original: old world
    salud-propensity sentiment --synthetic # score the synthetic transcripts (local model, slow, cached)
    salud-propensity master                # master file: synthetic (master world) + real calls, one row per call
                                           #   -> Phase 2/reports/pre_training_data.xlsx
    salud-propensity verify                # rebuild the master file's fields from the raw tables (separate code)
    salud-propensity qa                    # Stage 1 QA of the 84 real calls with the dashboard's prompt
                                           #   (SENDS the redacted transcripts to the LLM provider; cached)
    salud-propensity score-real [--test]   # final models -> scores for the real calls in phase2.* (team DB, or the
                                           #   'tests' branch with --test); --dry-run writes nothing
    salud-propensity export-onnx [--team]  # the Salud deployment package: final models as ONNX + scorecards, checked;
                                           #   --team: the five team families' final models as ONNX
                                           #   -> Phase 2/deploy/salud_propensity/models/

Real data is read from the Neon schema `final`; synthetic from the world folder in paths.PHASE2_WORLDS
(default "salud": Phase 2/data/synthetic_world_salud). Sentiment runs locally (nothing leaves the machine).
Outputs are gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from ...paths import DEFAULT_WORLD, PHASE2_REPORTS, PHASE2_WORLDS
from . import dictionary as D
from .snapshots import WINDOW_DAYS, build, fixed_date_world, open_balance, score_qa, score_sentiment, synthetic_qa
from .modeling import world_files
from .sources import load_real, load_synthetic

DATASET_XLSX = PHASE2_REPORTS / "propensity_dataset.xlsx"
SENTIMENT_CACHE = PHASE2_REPORTS / "sentiment_cache"
REAL_QA = PHASE2_REPORTS / "qa_real.csv"          # from `salud-propensity qa`


def summary(df: pd.DataFrame) -> pd.DataFrame:
    usable = df[df["label_reliable"] & df["window_complete"]]
    follow = usable[~usable["paid_on_call"]]
    rows = [
        ("Rows (one per patient per call date)", len(df)),
        ("Patients", df["guarantor_id"].nunique()),
        ("Rows without a known patient", int(df["guarantor_id"].isna().sum())),
        ("Rows whose patient has no accounts in the extract (label unreliable)",
         int((df["guarantor_id"].notna() & ~df["label_reliable"]).sum())),
        (f"Rows without a full {WINDOW_DAYS}-day window", int((~df["window_complete"]).sum())),
        ("Usable rows for the pre-call model (reliable label + full window)", len(usable)),
        ("  of which paid within 30 days", int(usable["paid_30d"].sum())),
        ("  pay rate", round(usable["paid_30d"].mean(), 3) if len(usable) else None),
        ("Usable rows for the post-call model (also no payment taken on the call)", len(follow)),
        ("  of which paid in days 1-30 after the call", int(follow["paid_after_call_30d"].sum())),
        ("Payment taken on the call", int(df["paid_on_call"].sum())),
        ("Rows with caller sentiment", int(df["caller_sentiment_overall"].notna().sum())),
        ("Rows with a QA score", int(df["qa_score"].notna().sum())),
        ("As-of dates", f"{df['as_of'].min():%Y-%m-%d} to {df['as_of'].max():%Y-%m-%d}"),
        ("Self-pay rule", D.SELF_PAY_RULE),
        ("Snapshot fields NOT used (taken after the calls, would leak the outcome)", ", ".join(D.LEAKING_SNAPSHOT_FIELDS)),
    ]
    return pd.DataFrame(rows, columns=["Item", "Value"])


def write_xlsx(real: pd.DataFrame, path=DATASET_XLSX) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet = real.copy()
    sheet["as_of"] = sheet["as_of"].dt.strftime("%Y-%m-%d %H:%M")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        sheet.to_excel(xw, sheet_name="Patient snapshots", index=False)
        D.as_frame().to_excel(xw, sheet_name="Data dictionary", index=False)
        summary(real).to_excel(xw, sheet_name="Summary", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in list(col)[:50])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 60)


def cmd_build(args) -> None:
    print("Loading the real package from Neon (schema final)…")
    real_world = load_real()
    sent = score_sentiment(real_world, SENTIMENT_CACHE / "real.csv")
    qa = pd.read_csv(REAL_QA).set_index("call_id")["qa_score"] if REAL_QA.exists() else None
    if qa is None:
        print("  (no real QA scores yet: `salud-propensity qa` sends the transcripts to the LLM provider)")
    real = build(real_world, sentiment=sent, qa=qa)
    write_xlsx(real)
    print(f"Wrote {DATASET_XLSX} ({len(real)} rows)")
    print(summary(real).head(13).to_string(index=False))

    print("\nLoading the synthetic world…")
    wdir = PHASE2_WORLDS[args.world]
    SYNTHETIC_CSV, SYNTHETIC_FIXED_CSV = world_files(args.world)
    syn_world = load_synthetic(wdir)
    cache = SENTIMENT_CACHE / ("synthetic.csv" if args.world == "original" else f"synthetic_{args.world}.csv")
    syn_sent = pd.read_csv(cache) if cache.exists() else None
    if syn_sent is None:
        print(f"  (no synthetic sentiment yet: run `salud-propensity sentiment --synthetic --world {args.world}`, then build again)")
    syn = build(syn_world, sentiment=syn_sent, qa=synthetic_qa(wdir))
    syn.to_csv(SYNTHETIC_CSV, index=False)
    s = summary(syn)
    print(f"Wrote {SYNTHETIC_CSV} ({len(syn)} rows); usable pre-call rows "
          f"{s.loc[5, 'Value']}, pay rate {s.loc[7, 'Value']}")

    # Fixed-date design: every patient with an open balance, scored on the world's cutoff date.
    cutoff = pd.Timestamp(json.loads((wdir / "manifest.json").read_text())["config"]["prediction_cutoff"])
    fixed = open_balance(build(fixed_date_world(syn_world, cutoff)))
    fixed.to_csv(SYNTHETIC_FIXED_CSV, index=False)
    print(f"Wrote {SYNTHETIC_FIXED_CSV} ({len(fixed)} patients with an open balance on {cutoff:%Y-%m-%d}); "
          f"pay rate {fixed['paid_30d'].mean():.3f}")


def cmd_sentiment(args) -> None:
    if args.synthetic:
        world = load_synthetic(PHASE2_WORLDS[args.world])
        name = "synthetic.csv" if args.world == "original" else f"synthetic_{args.world}.csv"
    else:
        world, name = load_real(), "real.csv"
    score_sentiment(world, SENTIMENT_CACHE / name)


def cmd_qa(args) -> None:
    world = load_real()
    print(f"Stage 1 QA of {len(world.transcripts)} real calls: the redacted transcripts are sent to the LLM provider.")
    score_qa(world, REAL_QA, limit=args.limit)
    print(f"Wrote {REAL_QA}. Run `salud-propensity build` to add the scores to the real snapshots.")


def cmd_master(args) -> None:
    from .master import MASTER_XLSX, build_master, write_master
    from .master import audit
    df = build_master(args.world)
    checks = audit(df)
    for name, ok, detail in checks:
        if not ok:
            print(f"  FAIL {name}: {detail}")
    if not all(ok for _, ok, _ in checks):
        raise RuntimeError("master file failed its integrity checks; not written")
    print(f"Integrity checks: {len(checks)}/{len(checks)} passed")
    write_master(df)
    print(f"Wrote {MASTER_XLSX} ({len(df)} rows)")
    print(df.groupby(["data_type", "split"]).agg(rows=("call_id", "size"), patients=("guarantor_id", "nunique"),
                                                usable=("label_usable", "sum"), pay_rate=("paid_30d", "mean")).round(3))


def cmd_verify(args) -> None:
    from .verify import main as verify
    if verify(args.sample):
        raise RuntimeError("the master file does not match an independent rebuild from the raw tables")
    print("Verify: every checked field matches the raw tables.")


def cmd_score_real(args) -> None:
    import os

    from ...llm_client import load_dotenv
    from ...phase1.store import database_url
    from .final_model import score_real, summary_text, write

    run = score_real()
    print(summary_text(run))
    if args.dry_run:
        print("Dry run: nothing written.")
        return
    load_dotenv()
    if args.test:
        url = os.environ.get("DATABASE_URL_TEST_UNPOOLED") or os.environ.get("DATABASE_URL_TEST")
        if not url:
            raise RuntimeError("DATABASE_URL_TEST is not set (the Neon 'tests' branch)")
        print("Target: Neon 'tests' branch")
    else:
        url = database_url(direct=True)
        print("Target: team database")
    out = write(url, run, created_by=os.environ.get("SALUD_APP_USER") or os.environ.get("USER"))
    print(f"Migrations applied: {', '.join(out['migrations_applied']) or 'none (up to date)'}; written {out['rows']} + {out['model_rows']} model scores; run {run['run_id']} is current.")


def cmd_export_onnx(args) -> None:
    from .export_onnx import DEPLOY, export

    if args.team:
        from .export_team_onnx import PRIVATE, PUBLIC, export_team
        export_team()
        print(f"Wrote {PUBLIC} (synthetic-only models) and {PRIVATE} (models trained with real calls; gitignored).")
        return

    m = export()
    for t, c in m["checks"].items():
        if t != "data_fingerprint":
            print(f"{t}-call: " + ", ".join(f"{k} {v:.1e}" if isinstance(v, float) else f"{k} {v}" for k, v in c.items()))
    print(f"Wrote {DEPLOY / 'models'} (manifest, ONNX, scorecards), templates/ and examples/.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="salud-propensity", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the combined sheet (real) and synthetic snapshots")
    b.add_argument("--world", choices=sorted(PHASE2_WORLDS), default=DEFAULT_WORLD, help="which synthetic world")
    s = sub.add_parser("sentiment", help="score transcripts with the local sentiment model (cached)")
    s.add_argument("--synthetic", action="store_true", help="the synthetic world instead of the real package")
    s.add_argument("--world", choices=sorted(PHASE2_WORLDS), default=DEFAULT_WORLD)
    q = sub.add_parser("qa", help="Stage 1 QA of the real calls (sends transcripts to the LLM provider; cached)")
    q.add_argument("--limit", type=int, help="maximum new LLM requests this run")
    m = sub.add_parser("master", help="the master file: synthetic + real calls, one row per call (pre_training_data.xlsx)")
    m.add_argument("--world", choices=sorted(PHASE2_WORLDS), default="master")
    v = sub.add_parser("verify", help="rebuild the master file's fields from the raw tables with separate code and compare")
    v.add_argument("--sample", type=int, default=600, help="synthetic rows to check (all real rows are checked)")
    r = sub.add_parser("score-real", help="score Salud's real calls with the final models and save them to phase2.* tables")
    r.add_argument("--test", action="store_true", help="write to the Neon 'tests' branch (DATABASE_URL_TEST)")
    r.add_argument("--dry-run", action="store_true", help="fit, check and summarise; write nothing")
    e = sub.add_parser("export-onnx", help="build the Salud deployment package (ONNX models + scorecards), with parity checks")
    e.add_argument("--team", action="store_true", help="the five team families' final models instead (ONNX, parity-checked)")
    args = ap.parse_args(argv)
    try:
        {"build": cmd_build, "sentiment": cmd_sentiment, "qa": cmd_qa, "master": cmd_master, "verify": cmd_verify,
         "score-real": cmd_score_real, "export-onnx": cmd_export_onnx}[args.cmd](args)
    except RuntimeError as e:
        sys.exit(f"Error: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
