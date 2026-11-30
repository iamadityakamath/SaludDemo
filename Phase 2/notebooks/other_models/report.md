# Other models (k-nearest neighbours, SVM, neural network, naive Bayes) · results

Task 6 (`Phase 2/Task/6_other_models.md`). Notebook: `other_models.ipynb` (runs top to bottom on a fresh kernel in about
11 minutes). Every run is in `results.csv` (308 rows, two `FINAL`). The notebook was started by Rudrakshi (screening and grid
code for each variant). Aditya finished the data-driven set choice, the real-data step, the selection rule, the final models,
the feature notes and this report.

## Final models

| Target | Variant | Feature set (n) | Real weight | CV AUC ± SE | Real AUC (within-group) | Synthetic test AUC (95% CI) | Calib. slope (test) | Top-20% capture (test) |
|---|---|---|---|---|---|---|---|---|
| Pre-call (`paid_30d`) | kNN, 200 neighbours, uniform weights (`Prep()` + `StandardScaler`) | tiers12 (7) | 0 | 0.708 ± 0.007 | **0.830** (fold SD 0.11; single model 0.824, 95% CI 0.70–0.93; n = 58) | 0.700 (0.675–0.723) | 1.05 | 0.33 |
| Post-call (`paid_after_call_30d`) | MLP, layers (32, 16), alpha 0.1, early stopping (`Prep()` + `StandardScaler`) | stable (5) | 0 | 0.801 ± 0.008 | 0.748 (fold SD 0.12; single model 0.749, 95% CI 0.59–0.89; n = 47) | 0.781 (0.755–0.805) | 1.09 | 0.41 |

Brier score: pre 0.208 (CV) / 0.208 (test) / 0.185 (real); post 0.174 / 0.177 / 0.199. Test PR-AUC 0.791 pre / 0.808 post.

## Compared with the rule baseline

| | Pre-call | Post-call |
|---|---|---|
| Rule "paid before, most recent first", real | 0.716 | 0.720 |
| **This model, real** | **0.830** | 0.748 |
| Rule, synthetic test | 0.677 | 0.677 |
| **This model, synthetic test** | **0.700** | **0.781** |
| Logistic regression, all features, honest CV (task file) | ~0.707 | ~0.797 |

- **Pre-call:** beats the rule on the synthetic test split (+0.023; the lower CI bound 0.675 is at the rule's level) and on real
  data (+0.11; the single-model 95% CI 0.70–0.93 only just includes the rule's 0.716).
- **Post-call:** clearly beats the rule on the synthetic test split (+0.104, because it uses the call outcome). On the 47 real
  post-call rows it is ahead by 0.03, well inside the noise (fold SD 0.12).
- **Does any of these beat logistic regression? No.** The best CV per variant is within about one SE of logistic regression:
  MLP 0.714 / 0.802, SVM 0.711 / 0.786, kNN 0.708 / 0.796. Naive Bayes is lower, at 0.690 / 0.774. On the same synthetic test rows, the paired
  bootstrap difference from each other family (logistic regression, decision tree, random forest, gradient boosting) is
  between −0.004 and +0.002, and every 95% interval includes 0.

## What I tried (screening and tuning: sets, settings, how many runs)

- **Screening (48 runs):** 4 variants on all 6 sets × 2 targets, all with `cv_eval` (no real data):
  - kNN: 15 neighbours, distance weights;
  - SVM (RBF): C 1, gamma "scale", sigmoid-calibrated (`CalibratedClassifierCV`, 3 folds);
  - MLP: one layer of 32, alpha 1e-3, early stopping;
  - naive Bayes: `Prep(log=False)` + quantile→normal + `GaussianNB`.
- **Tuning (222 runs):** each variant on its own 3 best sets per target from the screen, with the full grids from the task file:
  - kNN, 12 settings: `n_neighbors` 5–200 × uniform / distance. Sets: pre all, tiers12, top5; post tiers12, current, top5.
  - SVM, 9 settings: `C` 0.1 / 1 / 10 × `gamma` scale / 0.01 / 0.1. Sets: pre tiers12, all, l1_one_se; post tiers12, l1_one_se, all.
  - MLP, 16 settings: (16,) / (32,) / (64,) / (32, 16) × alpha 1e-4 … 1e-1. Sets: pre all, tiers12, l1_one_se; post l1_one_se, tiers12, stable.
  - Naive Bayes has nothing to tune.
- **kNN scaling study (8 runs):** the best tuned kNN per target with four preprocessing choices.
- **Real-data check (28 runs):** 4 candidates per target. Weights 0 / 1 / 5 / 20, but only 0 and 1 for kNN, which ignores weights.
- **Final (2 runs):** one `final_model` per target.

## What worked, what didn't (with numbers)

- **Pre-call, all three tunable variants end up level:** MLP 0.714 (all, (64,), alpha 1e-4), SVM 0.711 (all, C 10, gamma 0.01) and kNN
  0.708 (tiers12, k 200, uniform). The SE is about 0.009, so they can't be told apart.
- **Post-call, the MLP and kNN are level and the SVM is behind:** MLP 0.802 (tiers12, (64,), alpha 0.1), kNN 0.796 (tiers12, k 100, uniform),
  SVM 0.786. The SVM's best is more than one SE below the MLP.
- **kNN needs many neighbours and uniform weights.** The screening default (k 15, distance weights) gave only 0.665 / 0.760, with a
  calibration slope of 0.17 / 0.33 (badly over-confident). Tuned to k 100–200 uniform, it reaches 0.708 / 0.796 with slope 1.00 / 1.05.
  Distance weighting overfits here because many rows share identical features.
- **Scaling matters a lot for kNN, mostly post-call.** Best kNN by preprocessing:

  | Preprocessing | Pre (tiers12, k 200) | Post (tiers12, k 100) |
  |---|---|---|
  | `Prep(log=False)` only (raw) | 0.698 | **0.712** |
  | `Prep(log=False)` + standard scaler | 0.701 | 0.789 |
  | `Prep()` (log1p) + standard scaler | **0.708** | **0.796** |
  | `Prep(log=False)` + quantile → normal | 0.708 | 0.792 |

  Without scaling, post-call kNN loses 0.084. Large-range features such as days since placement swamp the 0/1 call-outcome
  flags in the distance. Log + standardising, or a quantile transform, fixes it.
- **SVM:** the sigmoid calibration keeps its probabilities usable (slope 1.03–1.11). It's the slowest model (3–4 s per CV run) and never the best.
- **MLP:** alpha barely matters: across 1e-4 … 0.1 the best AUC per set moves by at most 0.003, so strong regularisation costs
  nothing. Architecture matters more: the best per set differs by 0.006–0.014 between architectures. The smallest network (16,)
  is 0.04 worse on all 21 pre-call features (0.672 vs 0.714).
- **Naive Bayes, as expected, is a reference and not a candidate:** 0.668–0.690 pre and 0.757–0.774 post, with calibration slope 0.07–0.25 and
  Brier 0.24–0.35. Its independence assumption fails on the near-duplicate payment fields.

## Use of real data (weights tried, number of real looks, what changed)

- **Candidates (4 per target):** the best configuration of each of kNN, SVM and MLP by synthetic CV, plus the next best overall
  configuration. That gave pre kNN k 200 tiers12, SVM C 10 all, MLP (64,) all at alpha 1e-4 and 1e-3, and post kNN k 100 tiers12, SVM C 1 gamma 0.1 tiers12,
  MLP (64,) tiers12, MLP (32, 16) stable.
- **Weights:** 0 / 1 / 5 / 20 for SVM and MLP. kNN can't use sample weights (real rows would be added once at any weight), so
  only 0 and 1 were run for it, to save real looks.
- **Real looks: 30** in total: 28 in the real-data check and 1 inside each `final_model`. Every one is logged in `results.csv`.
- **Selection rule (section 9.4):** take the candidates within one SE of the best CV AUC, then the highest real AUC. If real AUCs are within
  0.02, take the simpler one, in this order: fewer features, no real weight, kNN before SVM before MLP, then more neighbours,
  smaller C, or fewer hidden units with a larger alpha.
  - **Pre:** all 4 candidates were within one SE. The highest real AUC was kNN k 200 at weight 0 (0.830). It is also the simplest of the
    runs within 0.02, so it was kept.
  - **Post:** the SVM (CV 0.786) is outside one SE of the best (0.802), so its high real AUC (0.805 at weight 20) did not count. Of
    the rest, the highest real AUC was 0.753 (MLP (32, 16) on `stable`, weight 20). The same model at weight 0 (real 0.748) is within 0.02
    and uses 5 features instead of 10, so it was chosen.
- **What the real data changed:**
  - Pre-call: it chose kNN over the slightly higher-CV MLP and SVM on all 21 features. Fewer features, and no real AUC difference worth chasing.
  - Post-call: it didn't override CV. The weight made no reliable difference, and weight 20 lowered the MLP (64,) to 0.722.
- **No real rows, IDs or real predictions appear in this report or the commit.** The real predictions are in `Phase 2/reports/tasks/other_models/` (gitignored).

## Feature notes (which features your models relied on; anything surprising)

Permutation importance of the final configurations on the synthetic training rows: in each of the 5 grouped folds, the model is fit on the
other folds, and the table shows the mean drop in held-out AUC when one feature is shuffled.

| Pre-call kNN (tiers12) | AUC drop | | Post-call MLP (stable) | AUC drop |
|---|---|---|---|---|
| days_since_last_payment | 0.079 | | days_since_last_payment | 0.105 |
| n_payments_90d | 0.011 | | action_payment_plan | 0.070 |
| days_since_first_placement | 0.008 | | n_payments_90d | 0.059 |
| days_since_last_placement | 0.005 | | days_since_first_placement | 0.022 |
| n_payments_365d | 0.004 | | promised_to_pay | 0.018 |
| paid_share_so_far | 0.002 | | | |
| last_payment_amount | 0.000 | | | |

- **Recent payment drives both models**, as in every other family. Post-call, a payment plan set up on the call is the second strongest signal.
- **kNN leans almost entirely on days since the last payment.** The other payment fields add little, because they are near-duplicates of it.
- **Nothing surprising:** the 5-feature `stable` set is enough for the post-call model, matching the feature-selection notes.

## Problems, doubts, open questions

- **Real AUCs are uncertain by about ±0.10–0.15** (58 / 47 rows). The pre-call real AUC (0.830), far above the test AUC (0.700), is most likely
  that noise, as for the other families (0.81–0.87).
- **The pre-call gain over the rule on the synthetic test split is small:** the lower CI bound (0.675) is at the rule's 0.677.
- **The post-call model doesn't clearly beat the rule on real calls** (0.748 vs 0.720).
- **kNN stores the whole training set.** For scoring in the app, a 200-neighbour lookup over about 6,600 rows is fast enough, but the model can't be read
  as rules or points. If one of these families were chosen, the MLP or a simpler family would be easier to ship.
- **The original notebook** (pushed directly to `main` on 27 Nov) had placeholder candidates in the real-data step and hard-coded finals that
  were never checked on real data, and it was never run to the end. This version replaces it. Nothing from the earlier version was scored on the test split.

## Environment (package versions; anything installed extra)

Python 3.11.14 · scikit-learn 1.9.1 · pandas 3.0.6 · numpy 2.4.6. Installed with `pip install -e '.[dev,model]'`; nothing else
added. `random_state` 42 for the MLP and the quantile transformer; kNN and the SVM have no randomness apart from the shared folds.
