# Salud payment propensity: how to score your patients and retrain the models

This folder is everything Salud needs to score patients on its own data, without the project's code: two ready-to-run
models (ONNX), the SQL that turns the CRM tables into the models' inputs, a script that scores an Excel workbook, and a
script that retrains the models on Salud's own history.

| | Before-call model (`pre_call`) | After-call model (`post_call`) |
|---|---|---|
| Question | Will this patient make a payment of their own from the call day to 30 days after? | After a call with no payment taken: will they pay from day 1 to 30 after it? |
| Use | Order the call list (who to call first) | Follow-up priority |
| Inputs | 7 payment-history and debt-age inputs + how the call comes about | the same 7 + payment plan set up, promise to pay, reached an agent |
| Accuracy (AUC) on unseen synthetic patients | 0.723 (95% CI 0.698–0.746) | 0.787 (0.761–0.811) |
| On Salud's 58 / 47 real package calls | 0.838 (rule 0.716) | 0.755 (rule 0.720) |

AUC = the chance a patient who pays is scored above one who doesn't (0.5 = coin toss). The rule = "patients who paid
before first, most recent payers first". The models were trained on synthetic data tuned to Salud's; step 6 confirms
them on Salud's own outcomes.

## What is in this folder

| Path | What it is |
|---|---|
| `models/pre_call.onnx`, `models/post_call.onnx` | The models. Input: a float table of the inputs (a blank "days since last payment" = never paid). Output: the probability. |
| `models/*_scorecard.json` | The same models as points tables: the exact points each input value adds (used for the reasons). |
| `models/manifest.json` | Versions, checksums, accuracy and the checks done when the models were built. |
| `models/team/` | The team families' final models as ONNX, for comparison (see "The team models"). |
| `sql/extract_inputs_tsql.sql` | SQL Server query: CRM tables → one row of inputs per call (or per patient for a work list). |
| `sql/extract_inputs_postgres.sql` | The same logic in PostgreSQL (the tested reference). |
| `make_workbook.py` | Splits the SQL result into the input workbook (`pre_call`, `post_call` sheets). |
| `score.py` | Scores the workbook: chance of paying, score, band, reasons. |
| `train.py` | Retrains the models on Salud's history and writes a new models folder. |
| `propensity_core.py` | Shared code of the three scripts. |
| `templates/input_template.xlsx` | Empty input workbook with a `data_dictionary` sheet. |
| `examples/example_input.xlsx`, `examples/example_training.xlsx` | Synthetic examples to try the scripts. |

## Step 1 · Install (once)

Python 3.10 or newer. In this folder:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-score.txt        # scoring only: numpy, pandas, openpyxl, onnxruntime
.venv/bin/pip install -r requirements-train.txt        # only if you will retrain (adds scikit-learn, lightgbm, onnx)
```

On Windows use `.venv\Scripts\pip` and `.venv\Scripts\python`. Try it on the example:

```bash
.venv/bin/python score.py --input examples/example_input.xlsx --output example_scores.xlsx
```

## Step 2 · Get the inputs out of the CRM (SQL → Excel)

Open `sql/extract_inputs_tsql.sql` in SQL Server Management Studio (or Azure Data Studio) on the database that holds the
CRM tables `salud_gphpvcontacthistory`, `salud_gphpvaccounts` and `salud_gphpvreceipts`. Set the block at the top:

| To get | Set | Rows you get |
|---|---|---|
| **A call list to rank** (before-call scores) | `@Mode = 'worklist'`, `@AsOf` = now (default), `@Channel` = how you will call (`Outbound Call, Campaign` or `Outbound Call, Manual`) | one per patient with accounts placed |
| **Calls already made** (after-call scores, back-tests) | `@Mode = 'calls'`, `@From` / `@To` = the call dates | one per phone call in the range |
| **Training data** (step 6) | `@Mode = 'calls'`, a range of at least 6–12 months that ended more than 30 days ago | one per call, with outcomes |

Run it, then right-click the results → **Save Results As…** → CSV (or copy them into Excel and save as `.xlsx`). Then:

```bash
.venv/bin/python make_workbook.py --extract extract.csv --out inputs.xlsx
```

`make_workbook.py` keeps patients with account data (`pre_call`) and, for calls with no payment taken on them, the
after-call rows (`post_call`). It prints how many rows went where.

**If your database stores option labels instead of codes, or other codes:** the codes are set once at the top of the
SQL (`@TXN_PAYMENT`, `@PAY_PATIENT`, `@TXN_INCLUDE`, `@DISP_CSR`, `@RES_PROMISED`, `@ACT_SETUP_PLAN`, `@ACT_UPDATE_PLAN`)
and in the `CASE` that turns `salud_ConnectionType` into words. They are the codes of the Oct 14 schema handoff:

| Field | Value | Code |
|---|---|---|
| `salud_TXNType` | Payment | 785570000 |
| `salud_PaymentType` | Patient Payment | 785570000 |
| `salud_ExcludeTransaction` | Include | 785570001 |
| `salud_CallDisposition` | Spoke with CSR | 100000005 |
| `salud_CollectionResult` | Promised to Pay | 785570003 |
| `salud_CollectionResult` | Paid … (taken on the call) | 785570000, 785570001, 785570011, 785570012 |
| `salud_ActionsTaken` (multi-select, comma-separated codes) | Set Up Payment Plan / Update Payment Plan | 785570006 / 785570015 |
| `salud_ConnectionType` | Inbound Call / Returned / Outbound Manual / Campaign / No Connection | 785570000 / 1 / 2 / 3 / 4 |

**Rules the SQL follows** (the models were trained this way; keep them if you write your own extract):
- a *patient payment* is a receipt with type Payment, payment type Patient Payment and Exclude Transaction = Include;
- history uses payments posted on **calendar days before** the as-of day; a payment on the call day is an outcome;
- `days_since_last_payment` is **empty** when the patient never paid (not 0);
- `last_payment_amount` is the total of all patient payments on the most recent payment day;
- debt age (`days_since_first_placement`, `days_since_last_placement`) is whole days between the placement's and the
  call's date **and time**; only accounts placed by the as-of day count;
- `paid_share_so_far` = patient payments since the first placement ÷ balance placed, capped at 1.

Every column is described in `templates/input_template.xlsx`, sheet `data_dictionary`.

## Step 3 · Check the SQL once, on known calls

`extract_inputs_postgres.sql` was tested on the 84 calls of the November 2026 package: it reproduces the training data's
inputs exactly (0 differences in every column), and its scores equal the project's. The T-SQL version has the same
logic. It was checked the same way through an automatic translation on CRM-coded copies of the tables (0 differences),
but it has not been run on SQL Server itself. So run it once with `@Mode = 'calls'` on a range that covers those 84
calls, keep only their call IDs, and compare these totals:

| Check | Expected |
|---|---|
| Calls | 84 |
| `has_account_data` = 1 | 61 |
| `payment_taken_on_call` = 1 | 15 |
| `outcome_known` = 1 (on your data, more, as time has passed) | 76 |
| On the 61 rows with account data: sum of `n_payments_90d` / `n_payments_365d` | 32 / 92 |
| … sum of `days_since_last_payment` / empty cells | 396 / 43 |
| … sum of `last_payment_amount` | 1,415.99 |
| … sum of `paid_share_so_far` | 3.9794 |
| … sum of `days_since_first_placement` / `days_since_last_placement` | 12,097 / 5,087 |
| … sum of `action_payment_plan` / `promised_to_pay` / `spoke_with_agent` | 7 / 13 / 44 |
| … channels | Inbound Call 38, Outbound Call, Campaign 17, Outbound Call, Manual 3, Outbound Call, No Connection 3 |

Small differences in debt age or payment counts are normal if accounts or receipts were added or corrected after the
package was exported. Large ones mean a code or a column name differs: fix them at the top of the SQL.

## Step 4 · Score

```bash
.venv/bin/python score.py --input inputs.xlsx --output scores.xlsx
```

It checks the inputs first (missing columns, text in number columns, negative values, a blank where only
`days_since_last_payment` may be blank, 90-day count above the 365-day count) and names the Excel rows to fix; it
won't score a sheet with errors. It also checks that the model files match their checksums, and that the ONNX model and
its points table agree on every row.

`scores.xlsx` has a sheet per model, sorted from the most to the least likely to pay:

| Column | Meaning |
|---|---|
| `rank` | 1 = most likely to pay |
| `chance_of_paying` | probability of a patient payment in the 30-day window (0–1) |
| `score` | 500 + points; 500 = even odds; **20 points double the odds** |
| `band` | A+ 80%+ · A 65–80% · B 50–65% · C 35–50% · D 20–35% · E under 20% |
| `lowers_the_score` / `raises_the_score` | the top reasons with their points, e.g. "has never made a payment (−12)", "last payment 11 days ago (+28)" |
| `points: …` | every reason's points (they add up to the score) |
| the inputs | as given, for checking |

## Step 5 · Use the scores well

- **Before-call:** call from the top of the list. Always pass the channel you will use. A campaign call scores lower
  (patients reached by campaign pay less often), but the order within one campaign list is the same.
- **After-call:** prioritise follow-ups by the after-call score. Its call-outcome points (a payment plan is +77, a
  promise +8) come from the synthetic data and are **not yet confirmed** on Salud's calls; confirm them in step 6.
- **Reasons:** show agents the top two or three. Payment recency and payments in the last 90 days carry most of the score.
- **Keep the rule as a benchmark** until step 6 confirms the model on your outcomes. A score predicts who pays; it doesn't
  show that calling them first changes what gets paid. Test that by comparing dollars collected on comparable lists
  ordered by the model and by the rule.

## Step 6 · Confirm on your outcomes, then retrain

Once calls are at least 30 days old, the SQL can add what happened. Extract a training set (step 2, "Training data"),
then:

```bash
.venv/bin/python make_workbook.py --extract training_extract.csv --out training.xlsx --training
.venv/bin/python train.py --input training.xlsx --out models_2027_01
```

`train.py` needs at least 1,000 patients per model (fewer: unreliable; `--force` to try anyway). About 1,000 calls with
known outcomes measure AUC to ±0.03; today's 58 real calls measure it only to ±0.13. It reports, per model:

- **cross-validation** (5 groups of patients) and a **time check** (trained on the older 80% of calls, tested on the newest
  20%), each for the new model, **the current models** and the rule;
- the time check's calibration slope (1.0 = the probabilities are right; below 1 = over-confident).

It writes a new folder (`models_2027_01/`: ONNX, points tables, `manifest.json`, `training_report.xlsx`). It never
overwrites `models/`.

The time check against the current models is the confirmation step 5 asks for: the current models have never seen your
data, so their AUC there is a fair real test.

## Step 7 · Switch to retrained models (or not)

Use the new folder when, on the time check, the new model's AUC is at least the current one's and beats the rule, and
its calibration slope is between about 0.8 and 1.2:

```bash
.venv/bin/python score.py --input inputs.xlsx --output scores.xlsx --models models_2027_01
```

Keep old folders: `manifest.json` records what each was trained on. Retrain every 3–6 months, or sooner if the share
paying in each band drifts from its predicted range (compare `band` with outcomes in a pivot table each month).

## The team models (for comparison)

Besides the final models, the project built five model families, one per teammate. Their final models are here as ONNX too,
to compare against or to use if Salud prefers one of them. They give a **probability and a band only**; the reasons come
from the final models, whose additive design makes them exact. On unseen synthetic patients they are all about as accurate
as each other (AUC 0.70 before the call, 0.78 after). The final before-call model is ahead of all five, because it also
knows the call channel.

| Family | Model | Before the call: model (test AUC) | After the call: model (test AUC) | Where |
|---|---|---|---|---|
| Logistic regression | L2 logistic regression | on splines, 21 history inputs (0.700) | 10 inputs (0.779) | before: **private**; after: `models/team/` |
| Decision tree | one decision tree | depth 5 + isotonic calibration (0.701) | depth 8 (0.782) | `models/team/` |
| Random forest | extra trees / random forest, 300 trees | 7 inputs (0.702) | 10 inputs (0.783) | **private** |
| Gradient boosting | LightGBM | 7 inputs (0.704) | monotone, 10 inputs (0.785) | `models/team/` |
| Other models | kNN / neural network | k-nearest neighbours, k 200 (0.699) | neural network (32, 16), 5 inputs (0.781) | `models/team/` |

**Private** models were trained with Salud's real package calls added, so they carry information from real patients. They
are delivered to Salud separately (`manifest_team.json` alongside them) and are never placed in a public repository.

Score with one of them:

```bash
.venv/bin/python score.py --input inputs.xlsx --output gb_scores.xlsx --model gradient_boosting
.venv/bin/python score.py --input inputs.xlsx --output rf_scores.xlsx --model random_forest --team-models path/to/private/team
```

Each model reads only the inputs its `manifest_team.json` entry lists. Logistic regression before the call also uses 14
extra history columns (account counts, balances, amounts paid, insurance payments and adjustments). Both SQL files produce
them, `make_workbook.py` keeps them in the sheets, and the data dictionary defines them. They were checked like the other
inputs: 0 differences on the 84 package calls.

**How they were checked** (`manifest_team.json`, per model):
- Each was refitted exactly as its teammate's notebook did, and its synthetic-test predictions were compared with the
  notebook's. Logistic regression, the decision trees, gradient boosting, kNN and the neural network are identical (up to
  1 × 10⁻¹⁶). Gradient boosting's settings were logged rounded to 6 decimals; the full values were recovered from the
  notebook's seeded search.
- The random forests are within 0.011, with the same test AUC to 0.0002. The notebook's exact run can't be rebuilt from its
  files, most likely because it ran on an earlier copy of the training file. The logged settings reproduce it far better
  than any other, so these are the shipped versions, with their own measured accuracy.
- ONNX matches each fitted model to about 1 × 10⁻⁷, except kNN. For 35% of patients, the 200th and 201st nearest
  neighbours are exactly as far apart, so which neighbours count is not uniquely defined. ONNX picks different but equally
  valid ones, which moves 26% of the probabilities by up to 0.04. The ranking holds: AUC 0.699 against 0.700.
- Rebuild them with `salud-propensity export-onnx --team` (in the project repository).

## Using the models outside Python

- **ONNX** runs in C#/.NET, Java, JavaScript, C++ and others through ONNX Runtime. Input `inputs`: float32 `[N, 10]`,
  columns in this order:
  - before-call: `n_payments_90d, days_since_last_payment, n_payments_365d, paid_share_so_far, last_payment_amount,
    days_since_first_placement, days_since_last_placement, ch_inbound, ch_campaign, ch_manual`;
  - after-call: the same 7, then `action_payment_plan, promised_to_pay, spoke_with_agent`;
  - `days_since_last_payment` = NaN when never paid, and the flags are 0/1 (`ch_inbound` = Inbound Call or Returned Call).
  - Output `probability`: float32 `[N]`.
- **Points tables** (`*_scorecard.json`) need no ML runtime at all. For each input, `steps` lists value ranges (`upper`;
  the last has none) and their points. A blank `days_since_last_payment` is first set to `never_paid_fill`, and the
  `never_paid` column is 1. Score = `base_score` + the points; probability = 1 / (1 + exp(−(score − 500) × ln2 / 20)).
  This can be done in SQL or Excel.

## How the package was checked

When the models were built (`models/manifest.json`, `checks`):

| Check | Largest difference |
|---|---|
| These models vs the project's final notebook (same predictions) | 1 × 10⁻¹⁶ |
| ONNX vs the original LightGBM model (float32 vs float64) | 1.3 × 10⁻⁷ |
| Points tables vs LightGBM | 1.4 × 10⁻¹⁵ |
| ONNX on Salud's 58 / 47 package calls vs the project's predictions | 2 × 10⁻⁷ |

Also checked:
- **The whole chain:** package tables → `extract_inputs_postgres.sql` → `make_workbook.py` → `score.py` gives the same
  scores and bands as the project's app for all 61 / 50 scorable calls.
- **A clean install:** `score.py` runs in a fresh environment with only `requirements-score.txt`.
- **Retraining:** `train.py` on `examples/example_training.xlsx` (the models' own training data) reproduces the shipped
  models exactly.

## Troubleshooting

| Message | Fix |
|---|---|
| `missing columns: …` | Run `make_workbook.py` on the SQL result unchanged; don't rename columns. |
| `… value(s) are not numbers (rows …)` | Text such as "N/A" in a number column: leave never-paid blank, use 0 elsewhere. |
| `… empty cell(s); only days_since_last_payment may be empty` | Blank inputs other than never-paid: check the SQL ran fully. |
| `channel: … unrecognised value(s)` | The channel is spelled differently: use the labels in the data dictionary (scored as "other" meanwhile). |
| `does not match its checksum` | A model file was changed or damaged: copy the models folder again. |
| `ONNX model and its scorecard disagree` | Files from different folders were mixed: use one folder as written. |
| `has N patients; at least 1000 are needed` | Extract a longer period, or wait for more outcomes. |

## Privacy

The shipped models were trained on synthetic data only and contain no patient information. Input and output workbooks
and retrained models contain or derive from patient data: keep them inside Salud's systems.

Questions: the project's analysis is in `Phase 2/progress/final-analysis.md` and the method in the team's explanation
document.
