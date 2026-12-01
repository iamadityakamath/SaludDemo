"""Turn the SQL extract (one table) into the workbook score.py or train.py reads.

    python make_workbook.py --extract extract.xlsx --out inputs.xlsx              # for scoring
    python make_workbook.py --extract extract.xlsx --out training.xlsx --training # for retraining

--extract is the result of sql/extract_inputs_tsql.sql saved as .xlsx or .csv (README, step 2). The rows are split as:
  pre_call  : has_account_data = 1
  post_call : has_account_data = 1 and payment_taken_on_call = 0 (only calls; a work list has no post_call rows)
  --training: also outcome_known = 1, and the outcome column is kept (paid_30d / paid_after_call_30d)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import propensity_core as core  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", required=True, type=Path, help="the SQL result (.xlsx or .csv)")
    ap.add_argument("--out", required=True, type=Path, help="the workbook to write")
    ap.add_argument("--training", action="store_true", help="keep only calls with a known outcome, with the outcome columns")
    args = ap.parse_args(argv)
    x = pd.read_csv(args.extract) if args.extract.suffix.lower() == ".csv" else pd.read_excel(args.extract)
    x.columns = [str(c).strip().lower() for c in x.columns]
    need = sorted(set(core.SHEET_COLUMNS["pre"] + core.SHEET_COLUMNS["post"] + ["payment_taken_on_call", "has_account_data", "outcome_known"]
                      + (list(core.LABEL.values()) if args.training else [])))
    missing = [c for c in need if c not in x.columns]
    if missing:
        sys.exit(f"Error: the extract lacks columns {missing}: run sql/extract_inputs_tsql.sql unchanged")
    flag = lambda c: pd.to_numeric(x[c], errors="coerce").fillna(0).astype(int) == 1  # noqa: E731
    base = flag("has_account_data")
    if args.training:
        base &= flag("outcome_known")
    sheets = {"pre": x[base], "post": x[base & ~flag("payment_taken_on_call") & x["call_id"].notna()]}
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        for t, df in sheets.items():
            extra = [c for c in core.EXTRA_HIST if c in df.columns]      # kept when the extract has them (team models)
            cols = core.SHEET_COLUMNS[t] + extra + ([core.LABEL[t]] if args.training else [])
            df[cols].to_excel(xw, sheet_name=core.SHEET[t], index=False)
    print(f"Wrote {args.out}: pre_call {len(sheets['pre']):,} rows, post_call {len(sheets['post']):,} rows "
          f"(left out: {int((~flag('has_account_data')).sum()):,} without account data"
          + (f", {int((flag('has_account_data') & ~flag('outcome_known')).sum()):,} whose 30 days haven't passed" if args.training else "") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
