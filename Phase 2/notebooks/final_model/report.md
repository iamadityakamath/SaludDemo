# Final model (monotone additive LightGBM) · results

The final analysis after the six model-family tasks. Full findings, explanations and recommendations:
[`Phase 2/progress/final-analysis.md`](../../progress/final-analysis.md). Notebook: `final_model.ipynb` (about 20 minutes on a
fresh kernel; run three times with identical results). Every run is in `results.csv` (248 rows, two `FINAL`).

## Final models

| Target | Variant | Feature set (n) | Real weight | CV AUC ± SE | Real AUC (within-group) | Synthetic test AUC (95% CI) | Calib. slope (test) | Top-20% capture (test) |
|---|---|---|---|---|---|---|---|---|
| Pre-call (`paid_30d`) | additive LightGBM (one input per tree), monotone; 3 leaves, min 60 per leaf, 2,000 trees, learning rate 0.01 | tiers12 + call channel (10) | 0 | 0.740 ± 0.009 | 0.838 (fold SD 0.10; n = 58) | **0.723 (0.698–0.746)** | 1.01 | 0.33 |
| Post-call (`paid_after_call_30d`) | the same model type and settings | tiers12 (10) | 0 | 0.802 ± 0.009 | 0.755 (fold SD 0.12; n = 47) | **0.787 (0.761–0.811)** | 1.08 | 0.41 |

Brier score (test): pre 0.201, post 0.174.

## Compared with the rule baseline

| | Pre-call | Post-call |
|---|---|---|
| Rule "paid before, most recent first", real | 0.716 | 0.720 |
| **Final model, real** | **0.838** | 0.755 |
| Rule, synthetic test | 0.677 | 0.677 |
| **Final model, synthetic test** | **0.723** | **0.787** |
| Best team family, same test rows | 0.704 (gradient boosting) | 0.785 (gradient boosting) |

Against each of the five team families on the same test rows (paired bootstrap): pre-call **+0.019 to +0.023**, every 95%
interval above 0; post-call +0.002 to +0.008, intervals include 0.

## What I tried (screening and tuning: sets, settings, how many runs)

248 logged runs, all on grouped 5-fold CV of the synthetic training rows with the shared code:
- **E1 (40 runs):** 4 model types (L2 logistic, spline logistic, LightGBM, additive LightGBM) × 6 pre-call / 4 post-call
  feature sets: the team sets, 10 engineered history features, call channel, post-call extras (IVR, contact type, interactions).
- **E3 (76 runs):** each patient counted once (weights 1 / calls); ensembles; a 30-setting LightGBM random search per target.
- **E4 (108 runs):** monotone additive model, 54-setting grid per target.
- **E5 (14 runs):** compact feature sets, with and without insurance and balance fields.
- **E6 (8 runs):** fair real-data scores of the candidates.
- **Learning curves (not in `results.csv`, in `learning_curve.csv`):** 12 generated worlds, 250 to 36,625 training patients,
  4 model types, with and without the generator's hidden traits.

## What worked, what didn't (with numbers)

- **Worked: the call channel** (inbound / outbound campaign / outbound manual): pre-call CV 0.717 → 0.742; outbound
  calibration 53% predicted vs 43% actual → 43% vs 43%. Within one channel the ranking is unchanged (campaign 0.697 → 0.695).
- **Didn't:**
  - engineered history features: +0.000;
  - patient weighting: −0.002 to +0.000;
  - ensembles: at most +0.0015;
  - deeper tuning: +0.000;
  - insurance and balance fields: −0.003.
- **Free:**
  - monotone constraints cost ≤ 0.002;
  - a 10-input set loses nothing against all candidates;
  - five random seeds move CV AUC by at most 0.0006.
- **More data:** 25× more patients add +0.010 (pre) / +0.006 (post). Adding the hidden traits on top adds another +0.011 / +0.008.

## Use of real data (weights tried, number of real looks, what changed)

`real_eval` only. **12 looks:**
- 8 compare the candidates (weights 0 and 5);
- 2 are inside `final_model`;
- 2 explain the real scores, as aggregates (calibration by group, main reasons).

Weight 5 changed real AUC by +0.006 / +0.003, so weight 0 was kept. Real data changed no choice: the model was chosen on CV,
and real data confirmed it was not worse. A shift check (real vs synthetic classifier, AUC 0.81) shows the real calls are on older
accounts (78 vs 30 days since last placement), with twice the balances and twice the outbound campaign calls.

## Feature notes (which features your models relied on; anything surprising)

**Share of score movement:**
- **Pre-call:** payment recency 36%, payments in 90 days 28%, channel 15%, debt age 15% (both fields), last payment size 6%.
- **Post-call:** recency 29%, payment plan on the call 21%, payments in 90 days 20%, promise to pay 9%.

**Surprising:** a last payment above about $1,000 lowers the score by about 20 points. A lump sum usually means the balance is nearly paid off.

**Insurance and adjustments** carry about 1–2% each and point nowhere clearly, in synthetic or real data. Points, shapes, reason codes and
typical patients are in the findings document, section 5.

## Problems, doubts, open questions

- **Trained on a simulation:** real AUCs rest on 58 / 47 rows (±0.13), all from one afternoon.
- **The channel's gain is between channels:** it helps the score's level for a campaign list, not the order inside it.
- **Ranking is not causation:** only a test of call orders, measured in dollars collected, shows the model's value.

## Environment (package versions; anything installed extra)

Python 3.11.14 · scikit-learn 1.9.1 · lightgbm 4.7.0 · pandas 3.0.6 · numpy 2.4.6 · matplotlib 3.11.2. Nothing installed. LightGBM runs
with fixed seeds, `deterministic=True` and `force_row_wise=True`.
