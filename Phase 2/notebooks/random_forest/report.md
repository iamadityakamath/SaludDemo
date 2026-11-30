# Random forest and extra trees · results

## Final models

| Target | Variant | Feature set (n) | Real weight | CV AUC ± SE | Real AUC (within-group) | Synthetic test AUC (95% CI) | Calib. slope (test) | Top-20% capture (test) |
|---|---|---|---|---|---|---|---|---|
| pre (`paid_30d`) | Extra trees (tuning row 110) | `tiers12` (7) | 5 | 0.7126 ± 0.0070 | 0.8414 | 0.7024 (0.6774–0.7262) | 1.273 | 33.1% |
| post (`paid_after_call_30d`) | Random forest (tuning row 5) | `tiers12` (10) | 1 | 0.8028 ± 0.0067 | 0.7469 | 0.7827 (0.7568–0.8068) | 1.127 | 41.0% |

Both final models: 300 trees, maximum depth 8, minimum leaf 5, `max_features` 0.3, `class_weight="balanced_subsample"`, `random_state` 42.

## Compared with the rule baseline

The rule is "paid before, most recent payers first."

| | Pre-call | Post-call |
|---|---|---|
| Rule, real rows | 0.7164 | 0.7204 |
| This model, real rows | 0.8414 | 0.7469 |
| Rule, synthetic test | 0.6772 | 0.6745 |
| This model, synthetic test | 0.7024 | 0.7827 |
| Logistic regression, all features, honest CV (from the task) | 0.707 | 0.797 |

The highest-scoring fifth of the synthetic test list contained 33.1% of eventual payers for pre-call and 41.0% for post-call.

## What I tried (screening and tuning: sets, settings, how many runs)

- **Screening (24 configurations):** random forest and extra trees on all six feature sets, for both targets.
- **Tuning (180 configurations):** three sets per target: `tiers12`, `all` and `current` for pre-call; `tiers12`, `l1_one_se` and
  `stable` for post-call. 15 random settings per algorithm and set, varying the number of trees, maximum depth, minimum leaf size,
  feature sampling and class weighting.
- Grouped 5-fold cross-validation on the synthetic training data, keeping calls from the same patient together.

## What worked, what didn't (with numbers)

- Tuning helped only a little: the best synthetic CV AUC rose from 0.7121 to 0.7140 pre-call and from 0.8025 to 0.8034 post-call.
  Several configurations stayed close after tuning.
- Both selected models cleared their one-standard-error CV cutoffs (0.7055 pre-call, 0.7968 post-call).
- The selected pre-call model was 0.0182 below the strongest real AUC and used 7 features instead of 21. The selected post-call
  model was 0.0100 below the strongest real AUC and used 10 features instead of 14. Both gaps were within the task's 0.02 margin,
  so I chose the smaller feature sets.

## Use of real data (weights tried, number of real looks, what changed)

- `real_eval()` compared three configurations per target at weights 0, 1, 5 and 20. The patients being scored were always kept out of the fit.
- **Real looks: 33**, including exploratory repeats and the calls inside `final_model()`.

## Feature notes (which features your models relied on; anything surprising)

Permutation importance on grouped synthetic validation folds, with the selected settings and real-data training weights: each
feature was shuffled in the validation fold and the drop in AUC recorded.

- **Pre-call:** days since the last payment had by far the largest effect (mean AUC drop 0.1311). Days since first placement and
  the number of payments in the last 90 days followed, at 0.0084 each.
- **Post-call:** days since the last payment (0.1048), then the payment-plan action (0.0553) and whether the patient promised to
  pay (0.0129). Days since first placement (0.0092) and the last payment amount (0.0077) had smaller effects.

## Problems, doubts, open questions

- The real evaluation had 58 pre-call and 47 post-call cases, so the estimated gains may change on a larger sample.
- The results measure how well the models rank payment likelihood. Whether changing the call order increases payments would need
  a separate evaluation.
- I ran the final synthetic evaluation once for pre-call and three times for post-call: the post-call runs included an alternate
  configuration and a repeat of the selected model. The submitted results keep one final entry per target. Duplicate screening and
  tuning entries were removed from the submitted CSV, leaving 204 distinct configurations (+ 2 `FINAL` rows).

## Environment (package versions; anything installed extra)

Python 3.11.9 · numpy 2.4.6 · pandas 3.1.1 · scikit-learn 1.9.1 · openpyxl 3.1.5 · ipykernel 7.4.0 · nbstripout 0.9.2
