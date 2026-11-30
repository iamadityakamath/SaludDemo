# Scorecard (weight-of-evidence bins + logistic regression) · results

## Final models

| Target | Variant | Feature set (n) | Real weight | CV AUC ± SE | Real AUC (within-group) | Synthetic test AUC (95% CI) | Calib. slope (test) | Top-20% capture (test) |
|---|---|---|---|---|---|---|---|---|
| pre (`paid_30d`) | Monotone bins (8), positive weights, C = 0.1 | `top5` (5 in, **3 used**) | 0 | 0.688 ± 0.009 | 0.715 | 0.684 (0.664–0.704) | 1.07 | 0.329 |
| post (`paid_after_call_30d`) | Monotone bins (12), positive weights, C = 1 | `tiers12` (10 in, **6 used**) | 0 | 0.782 ± 0.007 | 0.730 | 0.757 (0.731–0.782) | 1.04 | 0.412 |

Other test metrics: pre PR-AUC 0.744, Brier 0.208, log loss 0.595; post PR-AUC 0.775, Brier 0.180, log loss 0.536.

"Positive weights" means every logistic-regression weight is kept above zero. If a weight comes out negative, that
feature is dropped and the model is refitted. This is why fewer features are used than the set holds (see "What worked").

## The scorecards

Higher points = more likely to pay. 600 points = odds of 50:1 that the patient pays, and +20 points doubles the odds. A
patient's score is the sum of their bin's points over the features. Bin edges come from synthetic training data;
"share" is the share of synthetic training rows in the bin.

**Pre-call (who to call first)**: the score runs from 479 (never paid) to 554 (≥ 3 payments in 90 days, last one < 34 days ago, ≥ 5 in a year).

| Feature | Bin | Share | WoE | Points |
|---|---|---|---|---|
| Payments in last 90 days | 0 | 0.66 | −0.51 | 159 |
| | 1–2 | 0.18 | 0.64 | 172 |
| | 3 or more | 0.16 | 2.24 | 190 |
| Days since last payment | under 34 | 0.29 | 1.60 | 190 |
| | 34 or more | 0.10 | −0.30 | 160 |
| | never paid | 0.61 | −0.52 | 157 |
| Payments in last 365 days | 0 | 0.61 | −0.52 | 163 |
| | 1 | 0.13 | 0.26 | 166 |
| | 2–4 | 0.13 | 1.02 | 169 |
| | 5 or more | 0.13 | 1.98 | 173 |

**Post-call (follow-up priority)**: the score runs from 447 to 646.

| Feature | Bin | Share | WoE | Points |
|---|---|---|---|---|
| Payments in last 90 days | 0 | 0.69 | −0.53 | 72 |
| | 1 | 0.12 | 0.41 | 87 |
| | 2–3 | 0.11 | 1.52 | 106 |
| | 4 or more | 0.09 | 2.65 | 125 |
| Days since last payment | under 27 | 0.24 | 1.67 | 108 |
| | 27–38 | 0.03 | 0.95 | 96 |
| | 39–70 | 0.03 | −0.27 | 76 |
| | 71 or more | 0.06 | −0.52 | 72 |
| | never paid | 0.64 | −0.53 | 72 |
| Days since last placement | under 5 | 0.07 | −0.25 | 78 |
| | 5–69 | 0.85 | 0.01 | 81 |
| | 70 or more | 0.09 | 0.09 | 81 |
| Payment plan set up on the call | no | 0.91 | −0.18 | 75 |
| | yes | 0.09 | 2.74 | 161 |
| Promised to pay | no | 0.68 | −0.24 | 76 |
| | yes | 0.32 | 0.50 | 89 |
| Spoke with an agent | no | 0.22 | −0.55 | 74 |
| | yes | 0.78 | 0.15 | 82 |

Direction check (notebook section 6): every feature's points move only one way. More recent payments and more
payments give more points; never paid scores lowest. A payment plan on the call is worth +86 points, about 4 doublings
of the odds (odds × 20).

**Points formula: one sign differs from the task file.** I used (β·WoE + α/k)·factor + offset/k. The task file has a
leading minus, which is the credit-scoring convention where the event is the *bad* outcome. Here the event (y = 1) is
*paid*, so with the minus, higher points would mean *less* likely to pay. That contradicts the task's own
"higher points = more likely to pay" and its 600 = 50:1 anchor.

## Compared with the rule baseline

| Target | Rule AUC, real | Model AUC, real | Rule AUC, synthetic test | Model AUC, synthetic test |
|---|---|---|---|---|
| pre | 0.716 | 0.715 (−0.001) | 0.677 | 0.684 (+0.007) |
| post | 0.720 | 0.730 (+0.010) | 0.677 | 0.757 (+0.080) |

- **Pre-call: no better than the rule.** The 3-feature scorecard is essentially the rule ("recent payers first")
  written as points. The test CI (0.664–0.704) includes the rule's 0.677.
- **Post-call: clearly better than the rule** on the synthetic test (+0.08). On the real rows the gain (+0.01) is far inside
  the ±0.10–0.15 noise.
- **Against the other families, the scorecard trades accuracy for readability.**
  - Pre-call synthetic test: 0.684, against 0.700 (Avni's logistic regression) and 0.704 (Ananya's LightGBM).
  - Post-call synthetic test: 0.757, against 0.779 and 0.785.

## What I tried (screening and tuning: sets, settings, how many runs)

- **Screening: 44 runs.** All runs used grouped 5-fold CV on synthetic train, 8 bins and C = 1.
  - Plain bins, monotone bins, and monotone bins with positive weights, each on all six sets × both targets.
  - The four IV filters on the `all` set, both targets. The filters were IV > 0.02 and IV > 0.1, each with and without
    Spearman |ρ| > 0.8 pruning. They used monotone bins and were refitted inside every fold.
- **Tuning: 216 runs.** Each target's 3 best sets by screening CV were tuned with `n_bins` 5 / 8 / 12 × plain or monotone ×
  C 0.1 / 1 / 10 × free or positive weights (36 settings per set).
  - Pre-call sets: `current`, `top5`, `all` (with IV > 0.1).
  - Post-call sets: `all` (with IV > 0.02), `l1_one_se`, `tiers12`.
- **Real-data check: 24 runs, all through `real_eval`.** For each target, the best monotone, positive-weight
  configuration of each tuned set (3 candidates) was run at real weights 0, 1, 5 and 20.
- **Final:** one `final_model` call per target in the final run.
- `results.csv` holds all 286 rows: 44 + 216 + 24 + 2 FINAL.

## What worked, what didn't (with numbers)

- **Free weights scored highest but give unreadable scorecards.** Best tuned CV with free weights was 0.7005 pre /
  0.7904 post. With positive weights it was 0.6884 / 0.7846, a cost of about 0.012 / 0.006.
  - The cost comes from collinearity. The payment-history fields are near-copies (ρ 0.84–1.00), so with free weights
    some get negative weights.
  - In run 1, for example, `amount_paid_ever` got β = −1.7 next to `amount_paid_365d` at +1.4. Paying more ever then
    *lost* 76 points.
  - Positive weights keep one copy of each signal. Pre-call, they kept `n_payments_90d`, `days_since_last_payment` and
    `n_payments_365d`.
- **Monotone bins help more after tuning than at the screening defaults.** In screening, monotone bins beat plain bins on
  5 of 6 sets post-call and 4 of 6 pre-call. After tuning they are best on every tuned set, except pre-call `top5`, where
  plain bins lead by 0.001.
- **The number of bins and C barely matter.** Everything is within about 0.01 CV AUC for C ≥ 0.1. C = 0.001 lost
  0.014–0.018 in the first run.
- **The IV filters did not beat a good fixed set.** On `all`, the best was IV > 0.1 at 0.694 pre and IV > 0.02 at 0.790
  post. Adding correlation pruning cost a further 0.001–0.008.
- **Feature sets (best screening CV):**
  - Pre: `current` 0.700, `top5` 0.694, `all` 0.694, `stable` 0.691, `l1_one_se` 0.691, `tiers12` 0.687.
  - Post: `all` 0.790, `l1_one_se` 0.788, `tiers12` 0.788, `current` 0.785, `stable` 0.782, `top5` 0.780.
- **The final choice (section 9 rule, within monotone and positive-weight models):**
  - Pre-call: `top5` and `all` (IV > 0.1) tied on CV (0.688) and real AUC (0.715). Both reduce to almost the same
    model, so the one with fewer features was picked: `top5`, with 3 features used.
  - Post-call: 7 configurations were within 0.02 of the top real AUC (0.740). The rule picked the fewest features:
    `tiers12`, with 6 used, at weight 0.

## Use of real data (weights tried, number of real looks, what changed)

- **Weights tried:** 0, 1, 5 and 20 for every candidate. Weight 0 was as good or better in every case except
  post-call `tiers12`, which scored 0.740 at weight 1 against 0.730 at weight 0. That difference is well inside the noise, and the
  rule's tie-break kept weight 0. Weight 20 tended to be worse. So both finals use weight 0: the real rows only checked the models
  and never trained them.
- **Real looks:** 26 per run (24 in the check, plus 1 in each `final_model`). There were three full runs, so **78 looks in
  total**. Each run used the same fixed seeds; the real-data numbers for configurations that appear in more than one run
  are identical.
- **The synthetic test split was scored three times, not once. Why:**
  1. **Run 1 (no constraint).** The picks were pre IV > 0.1 on `all` (10 features used) and post monotone `tiers12`
     (10 features). Test AUC was 0.698 / 0.763, and real AUC 0.811 / 0.755.
     - The pre-call scorecard had 5 negative weights. Its points ran backwards for several payment features, which fails
       the task's direction check. So I added positive weights.
  2. **Run 2 (positive weights only).** The rule then picked a pre-call model with *plain* 12-bin cards on `current`.
     Its points zigzag across bins (for example across balance), which is no more readable.
     - Test AUC was 0.654 / 0.756, and real AUC 0.697 / 0.737.
  3. **Run 3 (monotone bins and positive weights, this report).** This is what a readable scorecard requires: every
     feature's points move one way.
  - Both changes were made for readability, which the scorecards and direction check show without the test split.
  - I saw the test scores along the way, though, so the test AUCs here are slightly less honest than a single look.
  - Run 1's free-weight pre-call model scored higher on real data (0.811). With 58 rows that's inside the noise, but
    it's worth knowing.
- **No real rows, IDs or real predictions appear in this report or the commit.** The real predictions and the two
  scorecard CSVs are in `Phase 2/reports/tasks/woe_scorecard/`, which is sent privately.

## Feature notes (which features your models relied on; anything surprising)

- **Information value on synthetic train** (monotone 8-bin WoE) matches the task file's expectations:
  - Pre-call: `n_payments_90d` 0.77, `days_since_last_payment` 0.75, `n_payments_365d` 0.65, `n_payments_ever` 0.65.
    The amount fields come next at about 0.4–0.47; everything else is below 0.12.
  - Post-call: `n_payments_90d` 0.81, `days_since_last_payment` 0.78, `n_payments_365d` 0.61, `amount_paid_90d` 0.53,
    `action_payment_plan` 0.47, `promised_to_pay` 0.12, `spoke_with_agent` 0.08. Sentiment and QA are below 0.09.
- **Pre-call, the card is all payment history.** Account counts, balances, insurance and adjustments all have IV ≤ 0.06.
  Once payment history is in, they add nothing a positive-weight model can keep.
- **Post-call, what happened on the call matters most.** A payment plan is the largest single item (+86 points). A
  promise to pay adds +12, and reaching an agent +8.
- **Surprises:**
  - Monotone merging collapses `days_since_last_payment` to "under 34 days / 34+ / never" pre-call. Finer bins don't
    rank more consistently.
  - The amount fields carry IV close to the counts but drop out under positive weights. Counts and recency win.
  - Sentiment and QA have no value beyond the outcome, as expected (they were sampled from the outcome).

## Problems, doubts, open questions

- **The pre-call scorecard doesn't beat the rule on real data.** Its value is explanation (points and reason codes), not
  ranking. If ranking matters more, the free-weight LightGBM or splines models are better. A scorecard could still
  serve as the explanation layer next to those models.
- **New accounts score low.** The "never paid" bin is 61% of rows and gets the lowest points. The watch list notes that
  new accounts pay 48% in Salud's data but 19% in the synthetic world, so this scorecard under-scores new accounts.
- **Calibration slope on real rows is about 1.27 pre-call and 0.48 post-call.** The synthetic test is fine (1.04–1.07).
  So the post-call probabilities are too extreme on real calls; recalibrate before using them as probabilities.
- **The points formula's sign differs from the task file** (see "The scorecards"). Aditya should confirm.
- **There were three test-split looks** (see "Use of real data").

## Environment (package versions; anything installed extra)

Python 3.13, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, nbconvert 7.17.2, nbstripout 0.9.2, ipykernel 7.4.
Nothing extra. The notebook was run top to bottom with `jupyter nbconvert --execute`, in about 4 minutes on CPU.
