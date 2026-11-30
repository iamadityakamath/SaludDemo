# Decision tree · results

Task 3 (`Phase 2/Task/3_decision_tree.md`). Notebook: `decision_tree.ipynb` (runs top to bottom on a fresh kernel in
about 1.5 minutes). Every run is in `results.csv` (340 rows, two `FINAL`).

## Final models

| Target | Variant | Feature set (n) | Real weight | CV AUC ± SE | Real AUC (within-group) | Synthetic test AUC (95% CI) | Calib. slope (test) | Top-20% capture (test) |
|---|---|---|---|---|---|---|---|---|
| Pre-call (`paid_30d`) | depth 5, min leaf 50, gini, isotonic calibration (3 folds) | tiers12 (7) | 0 | 0.706 ± 0.007 | **0.810** (fold SD 0.11; single model 0.800, 95% CI 0.68–0.91; n = 58) | 0.701 (0.677–0.723) | 1.11 | 0.33 |
| Post-call (`paid_after_call_30d`) | depth 8, min leaf 200, entropy, no pruning, no calibration | tiers12 (10) | 0 | 0.799 ± 0.008 | 0.714 (fold SD 0.15; single model 0.714, 95% CI 0.54–0.87; n = 47) | 0.782 (0.757–0.806) | 1.00 | 0.41 |

Brier score: pre 0.205 (CV) / 0.205 (test) / 0.195 (real); post 0.173 / 0.176 / 0.198.

## Compared with the rule baseline

| | Pre-call | Post-call |
|---|---|---|
| Rule "paid before, most recent first", real | 0.716 | 0.720 |
| **Decision tree, real** | **0.810** | 0.714 |
| Rule, synthetic test | 0.677 | 0.677 |
| **Decision tree, synthetic test** | **0.701** | **0.782** |
| Logistic regression, all features, honest CV (task file) | ~0.707 | ~0.797 |

- **Pre-call:** beats the rule on both synthetic test (+0.024) and real (+0.09). It matches logistic regression on CV (0.706 vs ~0.707).
  The real gain is large but uncertain: the 95% interval (0.68–0.91) includes the rule's 0.716.
- **Post-call:** clearly beats the rule on synthetic test (+0.105, because it uses the call outcome). On the 47 real
  post-call rows it is level with the rule (0.714 vs 0.720), so the call-outcome splits did not add ranking power on real calls.
  It matches logistic regression on CV (0.799 vs ~0.797).

## What I tried (screening and tuning: sets, settings, how many runs)

- **Screening (48 runs):** 4 variants on all 6 sets × 2 targets, all with `cv_eval` (no real data):
  - readable depth 3 / min leaf 100;
  - depth 5 / min leaf 50;
  - depth 5 + `class_weight="balanced"`;
  - depth 5 + isotonic calibration.
- **Tuning (240 runs):** for the 3 best sets per target (pre: all, tiers12, top5; post: tiers12, l1_one_se, stable),
  40 random settings each from the task grid:
  - `max_depth` 2–8;
  - `min_samples_leaf` 20 / 50 / 100 / 200 / 400;
  - `ccp_alpha` 0 / 1e-4 / 5e-4 / 1e-3 / 5e-3;
  - gini / entropy.
- **Extras (18 runs):** the best tuned setting per set with balanced class weights, isotonic and sigmoid calibration.
- **Real data (32 looks per run):** the 4 best configurations per target by CV AUC, each with real weight 0 / 1 / 5 / 20.
- **Choice:** the section 9.4 rule (within 1 SE of the best CV, highest real AUC, the simpler one if within 0.02),
  then `final_model` once per target.

## What worked, what didn't (with numbers)

- **A readable tree costs little before the call, more after.** The depth-3 tree on tiers12 scores CV 0.698 pre-call
  (best tree 0.707) but 0.775 post-call (best 0.800). Post-call needs more leaves to combine payment history with the
  call outcome (payment plan, promise to pay).
- **Isotonic calibration helps a little pre-call** and fixes the probability scale (slope 0.76 → 1.02 for depth 5).
  On deep post-call trees with min leaf 200 it hurt (0.799 → 0.769). The 3 calibration folds leave each tree too few
  rows per leaf.
- **Balanced class weights:** no AUC change (±0.002). They distort the probabilities, so I didn't use them.
- **Feature sets barely matter for trees:** pre-call CV ranges from 0.687 to 0.706 across the six sets, and post-call
  from 0.774 to 0.800. The tree finds the same few features in every set. tiers12 was best or tied for both targets.
- **Pruning (`ccp_alpha`)** had little effect once `min_samples_leaf` was ≥ 100. The best settings use 0 to 5e-4.

## Use of real data (weights tried, number of real looks, what changed)

- **Weights 0, 1, 5 and 20 on the 4 best configurations per target.** Mean real AUC by weight:
  - pre: 0.803 / 0.805 / 0.806 / 0.787;
  - post: 0.713 / 0.711 / 0.719 / 0.692.

  Weight 5 is marginally best and weight 20 always hurts (the tree starts fitting the few real rows). The differences are
  far smaller than the real fold-to-fold spread (SD 0.11–0.15), so both final models use weight 0 (synthetic only),
  as the simplicity rule says.
- **Real looks:** 34 per complete run (32 candidates + 2 finals). The notebook ran three times (see Problems), so
  **102 looks in total**, and the synthetic test split was scored **three times**. The choice and the final numbers
  were identical in all three runs; the test score did not influence any decision.

## Feature notes (which features your models relied on; anything surprising)

- **Pre-call:** `days_since_last_payment` carries 83% of the tree's impurity decrease. Then:
  - `days_since_last_placement` 6%;
  - `n_payments_365d` 4%;
  - `last_payment_amount` 4%;
  - `paid_share_so_far` 2%;
  - `days_since_first_placement` 2%.

  The first split is "paid in the last 30 days". In the depth-3 tree, 62–98% of those pay in the next 30 days, against 30–54% of the rest.
  This is the rule baseline's logic, refined.
- **Post-call:** `days_since_last_payment` 53%, `action_payment_plan` 30%, `n_payments_365d` 6%,
  `days_since_first_placement` 4%, `promised_to_pay` 3%.
  - For patients without a recent payment, a payment plan set up on the call means 92% pay.
  - A promise to pay means 29–47% pay.
  - Neither means 13–39% pay.
- **The rules make sense:**
  - more recent and more frequent payments lead to higher rates;
  - a fresh placement (≤ 1 day) without recent payment is low (24–30%);
  - a payment plan on the call is the strongest call signal.
- **Surprising:** `spoke_with_agent` appears once, with a tiny effect (24% vs 28%). Sentiment and QA features
  (in the larger sets) were never chosen.

Rules of both final trees and of the two depth-3 trees, with the payer share and size of every leaf: notebook section 8.

## Problems, doubts, open questions

- **Bug in the shared code (fixed in all six task files):** `log_result` appended rows but wrote the column header
  only once. The first real-data row, which has extra columns, made `results.csv` unreadable (`ParserError`).
  - The first run failed at the last cell for this reason.
  - `log_result` now rewrites the file with every column.
  - Teammates need to pull the updated task files.
- **Second re-run:** two presentation fixes.
  - The rules now print each leaf's payer share instead of "class 0/1".
  - The simplicity tie-break now also prefers no class weights. The first pick was the balanced twin of the same
    tree, with identical CV and real AUC, and had won only by list order.
- **The post-call real result is weak:** 47 rows, and the tree doesn't beat the rule. It's possible that the synthetic
  call-outcome effects (payment plan → pays) are stronger than in Salud's real calls.
- **The real AUC is very uncertain:** 58 / 47 rows, fold SD 0.11–0.15. The pre-call gain over the rule (0.81 vs 0.72)
  is suggestive, not proven.

## Environment (package versions; anything installed extra)

Python 3.11.14 · scikit-learn 1.9.1 · pandas 3.0.6 · numpy 2.4.6 · project install `.[dev,model]`, nothing extra.
