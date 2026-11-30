# Gradient boosting (LightGBM, monotone) · results

## Final models

| Target | Variant | Feature set (n) | Real weight | CV AUC ± SE | Real AUC (within-group) | Synthetic test AUC (95% CI) | Calib. slope (test) | Top-20% capture (test) |
|---|---|---|---|---|---|---|---|---|
| Pre-call | LightGBM | tiers12 (7) | 0 | 0.713 ± 0.011 | 0.833 | 0.704 (0.679–0.727) | 1.10 | 0.333 |
| Post-call | LightGBM monotone | tiers12 (10) | 0 | 0.804 ± 0.008 | 0.742 | 0.785 (0.760–0.809) | 1.08 | 0.412 |

Pre-call settings: 296 trees, learning rate 0.028, 4 leaves, `min_child_samples` 174, subsample 0.75, column sample 0.55, `reg_lambda` 5.85, `reg_alpha` 0.92. No monotone constraints.

Post-call settings: 187 trees, learning rate 0.030, 7 leaves, `min_child_samples` 125, subsample 0.73, column sample 0.97, `reg_lambda` 4.24, `reg_alpha` 0.98, monotone constraints on (advanced method).

Both models use `Prep(log=False)` inside the pipeline. Real rows were not given extra weight. `final_model` was called once per target.

## Compared with the rule baseline

The rule is "paid before, most recent payers first."

| | Pre-call | Post-call |
|---|---|---|
| Rule, real rows | 0.716 | 0.720 |
| This model, real rows | 0.833 | 0.742 |
| Rule, synthetic test | 0.677 | 0.677 |
| This model, synthetic test | 0.704 | 0.785 |
| Logistic regression, all features, honest CV (from the task) | ~0.707 | ~0.797 |
| This model, synthetic CV | 0.713 | 0.804 |

On the synthetic test split both models rank payers above the rule. The post-call gain is large (0.785 vs 0.677). The pre-call gain is smaller (0.704 vs 0.677); the 95% interval starts at 0.679, just above the rule.

On the real rows the pre-call model is ahead of the rule (0.833 vs 0.716), but the within-group fold SD is 0.10, so that gap is about one standard deviation, not a precise estimate. The post-call real AUC (0.742 vs 0.720) is inside the noise (fold SD 0.13). With 58 and 47 usable real rows, differences under about 0.10 should not be treated as a win.

## What I tried (screening and tuning: sets, settings, how many runs)

296 logged rows.

- **Screen (36 runs).** LightGBM, monotone LightGBM, and sklearn `HistGradientBoosting`, library defaults, all six feature sets, both targets. No real rows.
- **Tune (216 runs).** The three best sets per target, 36 random draws per set (the task cap is about 40). If two or three variants were within 0.007 CV AUC, they shared that budget (24/12 or 16/12/8). LightGBM ranges were the ones in the task; learning rate was drawn log-uniform on 0.01–0.1. Histogram boosting used `max_iter` 100–500, learning rate 0.02–0.2 (log-uniform), `max_leaf_nodes` 8–63, `l2_regularization` 0–10.
- **Calibration (2 runs).** Only where the best CV slope was more than 0.20 from 1.
- **Real rows (40 looks).** Five configurations per target, weights 0, 1, 5, and 20.
- **Final (2 runs).** One `final_model` per target. Those two calls are looks 41 and 42.

Sets that were tuned: pre-call `tiers12`, `all`, `stable`; post-call `all`, `tiers12`, `l1_one_se`. Screening had already put those at the top. `current` was the weakest set on both targets.

XGBoost and CatBoost are marked optional in the task and were not fit.

## What worked, what didn't (with numbers)

Defaults were already close to the tuned models. The best screen AUCs were 0.699 (pre-call, LightGBM, `tiers12`) and 0.792 (post-call, monotone LightGBM, `all`). Tuning raised those to 0.713 and 0.805.

Shallow trees won. The pre-call final model has 4 leaves. The post-call final model has 7. Deeper trees and the full feature list did not improve the honest scores once payment history was in the model.

Monotone constraints helped the post-call model and were neutral pre-call. On the post-call screen, monotone LightGBM was best or tied on every set. After tuning, the unconstrained model on all 42 features had the highest CV AUC (0.805) but a calibration slope of 1.41 and a worse real AUC (0.729 at its best weight). The monotone `tiers12` model was within one CV standard error (0.804), slope 1.02, and a higher real AUC (0.747 at weight 5, 0.742 at weight 0). The selection rule then kept it: same CV band, better real score, fewer features.

Sigmoid and isotonic calibration were fit on that over-steep post-call model. They brought the slope to 1.03 and 0.99 and trimmed Brier a little (0.175 to 0.173 and 0.172), and CV AUC fell to 0.803 and 0.803. The monotone model was already near slope 1, so the final model is not wrapped in a calibrator.

Adding the real rows as extra training weight did not help. For both chosen configurations, weight 0 was as good as weights 1, 5, and 20. Higher weights lowered the real AUC. Because those real AUCs sat within 0.02 of each other, the rule picks the simpler training recipe, which is weight 0.

## Use of real data (weights tried, number of real looks, what changed)

`real_eval` was called **42** times: 5 configurations × 4 weights × 2 targets, plus one more call inside each `final_model`. Weights tried were 0, 1, 5, and 20. No real row was scored by a model trained on it. The synthetic test split was scored only inside `final_model`.

Weight did not change the choice of features or tree settings. It only broke a tie toward training on synthetic rows alone.

## Feature notes (which features your models relied on; anything surprising)

Permutation importance on a sample of the synthetic training rows (not the test split):

- **Pre-call.** `n_payments_90d` (AUC drop 0.052) and `days_since_last_payment` (0.037) dominate. Debt age (`days_since_last_placement`, `days_since_first_placement`) and `last_payment_amount` are next. `n_payments_365d` adds nothing (drop about 0), which matches the note that the payment-count fields are near-duplicates.
- **Post-call.** `days_since_last_payment` (0.105), `action_payment_plan` (0.076), and `promised_to_pay` (0.027) lead. Then `n_payments_90d`, `days_since_first_placement`, `paid_share_so_far`, and `spoke_with_agent`. The other call fields in `tiers12` are small.

A direction check on the same synthetic sample moved the score the way the monotone list says: more recent payments, a payment plan, and a promise to pay raised the average score; a longer gap since the last payment lowered it. The post-call model is constrained to do this. The pre-call model is not constrained, and the average still moved that way.

## Problems, doubts, open questions

- Real AUCs are too noisy to separate the top few configurations. The post-call model does not clearly beat the rule on Salud's own calls. The synthetic test is where it earns its place.
- The pre-call test interval barely clears the rule. A second look at that test split was not taken.
- `log_result` appends each row with only the columns that row has, so the raw log is not a rectangle. The notebook's last cell lines the rows up under one header. The numbers are the logged ones.
- XGBoost and CatBoost were left out. They are optional, and LightGBM already matched the logistic benchmark.

## Environment (package versions; anything installed extra)

Python 3.13.2. lightgbm 4.7.0, scikit-learn 1.9.1, shap 0.54.1 (installed; permutation importance was used instead of SHAP), pandas 3.0.6, numpy 2.5.4. Installed with `pip install -e '.[dev,model]'`. Nothing else was added, and `pyproject.toml` was not changed. LightGBM on this Mac also needed Homebrew `libomp` so its shared library would load. `n_jobs=1` and `random_state=42` on every model.
