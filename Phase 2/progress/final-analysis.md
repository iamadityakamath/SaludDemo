# Final analysis: payment propensity models — what works, why, and what to do next

The last step after the six model-family tasks. Notebook: `Phase 2/notebooks/final_model/final_model.ipynb` (runs top to
bottom on a fresh kernel in about 20 minutes; run three times with identical results). Every experiment is logged in
`Phase 2/notebooks/final_model/results.csv` (248 runs, two `FINAL`). Figures: `Phase 2/notebooks/final_model/figures/`.
Date: 2026-11-30.

---

## 1 · In one page

| | Pre-call model (before calling) | Post-call model (after the call) |
|---|---|---|
| Question | Will the patient make a payment within 30 days? | Will they pay in the 30 days after this call? |
| **Final model** | Monotone additive model (boosted GAM), 10 inputs | Same type, 10 inputs |
| Inputs | payment recency, payments in 90 days / a year, last payment size, share paid, debt age (2), **call channel** (3) | the same history (7) + payment plan set up, promise to pay, reached an agent |
| **Synthetic test AUC** (one look, 95% CI) | **0.723** (0.698–0.746) | **0.787** (0.761–0.811) |
| Best of the 5 team families, same test rows | 0.704 | 0.785 |
| Gain over every team family (paired bootstrap) | **+0.019 to +0.023, all CIs above 0** | +0.002 to +0.008, CIs include 0 |
| Real rows, fair (`real_eval`, 58 / 47 rows) | **0.838** (fold SD 0.10) | 0.755 (fold SD 0.12) |
| Rule "paid before, most recent first", real / test | 0.716 / 0.677 | 0.720 / 0.677 |
| Calibration, test (slope; Brier) | 1.01; 0.201 | 1.08; 0.174 |
| Payers caught in the top 20% (test) | 33% | 41% |

**The five things to know**

1. **The models have reached what this data can tell.** Across 248 experiments — five model families, engineered
   features, ensembles, patient weighting, 30-setting and 108-setting tuning — nothing beat the plain team models on the
   same inputs by more than 0.002 AUC, except **one new input: the call channel**.
2. **The call channel is the one real gain (+0.025 CV, +0.02 on the test split), and it fixes the probabilities.**
   Before, the pre-call model predicted 53% for outbound calls where 43% paid (campaign calls: 53% vs 36%); now 43% vs 43%.
   Honest limit: within one channel (one campaign call list) the ranking does not improve (0.697 → 0.695). The channel
   helps the *level* of the score (expected dollars, tier cut-offs, staffing), not the *order* inside one list.
3. **Payment history is almost everything.** Payment recency and payments in the last 90 days carry 64% of the
   pre-call score's movement; add a payment plan set up on the call and they carry 70% of the post-call score.
   Insurance, balances and account counts carry almost nothing, in synthetic and in real data (section 5).
4. **More of the same data adds little: about +0.01 AUC at 25× today's size.** Even perfect knowledge of each patient's
   hidden traits (ability and willingness to pay) adds only another +0.01. What limits accuracy is month-to-month
   chance in whether a non-payer starts paying — not the model and not the amount of data (section 4).
5. **The largest risk is that the model learned from a simulation.** Real calls differ from the synthetic ones (a
   classifier tells them apart with AUC 0.81: older accounts, twice the balances, twice the outbound campaign calls).
   The model ranks Salud's real patients well (0.84 vs the rule's 0.72), but on 58 rows that is ±0.13. **The most
   valuable next data is Salud's own outcomes** — about 1,000 labeled real calls make the real test precise to ±0.03
   and let the model be trained on real data (section 6).

---

## 2 · Where the models failed, and why

**61% of calls are from patients who have never paid**, and the team models could barely rank them (AUC 0.55 within that
group). Knowing only the payment segment gives AUC 0.683 of the full model's 0.711 (pre-call, team LightGBM, synthetic train):

| Segment | Share of calls | Pay rate | Model AUC within the segment |
|---|---|---|---|
| Never paid | 61% | 44% | **0.55** |
| Paid in the last 35 days | 29% | 86% | 0.75 |
| Paid 36–95 days ago | 5% | 52% | 0.51 |
| Paid over 95 days ago | 5% | 47% | 0.52 |

**Why never-paid patients are hard:** the synthetic data (tuned to 55 statistics of Salud's data) follows a payment
*habit*. Each month a non-payer starts paying with a probability that grows with the age of the debt and depends on
traits no table records (ability, willingness, hardship); a payer keeps paying with a probability that depends on
ability. Once a patient pays, the history shows it (recency, count). Before that, the history is empty, so all
never-paid patients look alike.

**What did separate never-paid patients: how the call happened.**

| Never paid, and the call was… | Synthetic pay rate (calls) | Real pay rate (calls) |
|---|---|---|
| Inbound (the patient called) | 46% (3,149) | 48% (23) |
| Outbound campaign | 27% (625) | **7% (14)** |
| Outbound manual | 62% (208) | – (1) |

A patient who calls in is often calling to pay; a campaign call often ends in the phone menu (IVR) without reaching an
agent. 72% of the training calls are inbound, but a call list is outbound, so a model that ignores the channel
over-predicts for the people it is used on. With the channel, AUC within never-paid patients rises from 0.57 to 0.61.

---

## 3 · What was tried, what worked, what didn't (grouped 5-fold CV, synthetic train, SE ≈ 0.008–0.010)

| Experiment | Pre-call CV AUC | Post-call CV AUC | Verdict |
|---|---|---|---|
| Team best: logistic regression on splines, all 21 / tiers12 | 0.717 | 0.804 | reference |
| Plain L2 logistic regression | 0.705 | 0.798 | splines matter for linear models |
| LightGBM / additive LightGBM | 0.713 / 0.709 | 0.804 / 0.801 | same as splines |
| **+ call channel** (inbound / campaign / manual) | **0.742** | already in (`inbound`) | **the one gain** |
| + 10 engineered history features (paid last cycle, lapsed payer, regularity, average payment, remaining share, new debt, insurance activity, linked accounts …) | 0.717 (+0.000) | – | no gain: the models already extract them |
| Post-call: + those 10 + channel + IVR, left message, contact type, promise × payer, plan × never-paid (tiers12 base) | – | 0.804 (+0.000) | no gain |
| Each patient counted once (weights 1 / calls) | 0.740 (−0.002) | 0.804 (+0.000) | no gain |
| Average of spline LR + LightGBM (+ additive) | 0.742 (+0.000) | 0.806 (+0.0015) | no real gain |
| LightGBM, best of 30 random settings | 0.738 | 0.805 | no gain over defaults |
| Monotone additive model, 108-setting grid | 0.740 | 0.803 | equal to the best; chosen |
| Compact sets (10 inputs) vs all candidates | 0.740 vs 0.738 | 0.802 vs 0.801 | nothing lost by being compact |
| + 4 insurance and 2 balance fields | 0.737 (−0.003) | 0.799 (−0.003) | no gain |
| Different random seeds (5) | spread 0.0006 | spread 0.0002 | stable |

**Within each channel** (does the channel help rank one call list?), spline LR, out-of-fold:

| Channel | AUC without channel | AUC with channel | Mean prediction without → with | Pay rate |
|---|---|---|---|---|
| Inbound | 0.727 | 0.726 | 0.58 → 0.60 | 0.60 |
| Outbound campaign | 0.697 | 0.695 | **0.53 → 0.36** | 0.36 |
| Outbound manual | 0.602 | 0.593 | 0.54 → 0.65 | 0.66 |

**Why the final model is the monotone additive model:** within one SE of the best CV AUC and equal on real data (section
9.4 rule: then take the simpler, more explainable model). It is a sum of one shape per input, so every score splits
exactly into reasons; the monotone constraints guarantee that more recent or more frequent payments, a promise or a plan
never *lower* a score (the team's logistic regression gave some inputs signs that read backwards, e.g. a higher share
already paid lowering the score). Real weight 0 (training on synthetic only): weight 5 changed the real AUC by +0.006 / +0.003.

---

## 4 · What more data would do (learning curves; 12 new worlds, 36,625 training patients, 7,302 unseen for evaluation)

Same generator and settings as the master file, seeds 701–712, rows built with the same code (checked: rebuilding the
master world reproduces every model input of the master file exactly).

| Training patients | Pre-call: additive / small GBM / flexible GBM | Post-call: additive / small GBM / flexible GBM |
|---|---|---|
| 250 | 0.717 / 0.713 / 0.697 | 0.783 / 0.768 / 0.776 |
| 1,000 | 0.736 / 0.739 / 0.712 | 0.803 / 0.805 / 0.782 |
| **1,477 (today)** | **0.740 / 0.743 / 0.716** | **0.804 / 0.806 / 0.788** |
| 6,000 (4×) | 0.746 / 0.749 / 0.737 | 0.806 / 0.808 / 0.804 |
| 36,625 (25×) | 0.747 / 0.750 / **0.753** | 0.807 / 0.809 / **0.812** |
| 36,625 + hidden traits (oracle) | 0.756 / 0.759 / **0.764** | 0.815 / 0.816 / **0.820** |
| Hidden traits alone | 0.583 | 0.590 |

![learning curves](../notebooks/final_model/figures/learning_curve.png)

**What this means**
- **Today's models are close to the ceiling of this kind of data.** 25× more rows of the same fields lift the best model by
  +0.010 (pre-call: 0.743 → 0.753) and +0.006 (post-call: 0.806 → 0.812). Most of the gain for the small models comes by 4×
  (about 6,000 patients).
- **With much more data, switch to a flexible model.** Below ~6,000 patients the small, constrained models win; past
  ~24,000 a deep gradient-boosted model overtakes them (it can learn interactions, e.g. channel × history). So the model
  choice should be revisited when data grows; the code for both is in the notebook.
- **Better data about the person is worth about the same as 25× more rows (+0.01).** In this world, a patient's ability
  and willingness show up in their payment history once they have paid; for never-paid patients, what happens next month
  is largely chance. Data that would genuinely help is **data that is not about the person but about the debt's
  situation** — see section 6.
- **These curves describe the simulation.** In Salud's real world, more *real* data matters far more than these numbers
  show, because it removes the simulation gap and may contain signals the simulation does not have.

---

## 5 · Why a patient gets a low or a high score

### 5.1 How the score is built

The final models are additive: **score = 500 + the points from each input**; **20 points double the odds of paying**
(the credit-scorecard convention; 500 = even odds). Every point comes from one input alone, so a score can always be
taken apart into reasons, exactly. (Probability = 1 / (1 + e^−(score − 500)/28.85); a displayed whole-point score
differs from the model's probability by at most 0.005.)

### 5.2 Which inputs carry the weight ("where the stress is")

Share of all score movement (mean absolute points, synthetic training rows):

| Reason | Pre-call | Post-call |
|---|---|---|
| **Payment recency** (days since last payment; never paid) | **36%** | **29%** |
| **Payments in the last 90 days** | **28%** | 20% |
| **Payment plan set up on the call** | – | **21%** |
| Call channel | 15% | – |
| Promised to pay on the call | – | 9% |
| Age of the newest account | 8% | 7% |
| Age of the debt (first placement) | 7% | 7% |
| Size of the last payment | 6% | 3% |
| Reached an agent | – | 4% |
| Payments in the last year; share of the debt already paid | 1% | 1% |

(The last two overlap with "payments in the last 90 days"; the model gives that shared information to the 90-day count.)

### 5.3 The shape of each effect (pre-call; figure `figures/shapes_pre.png`)

| Input | Effect (points) | Why it makes sense |
|---|---|---|
| Days since last payment | 0–27 days: **+28**; 27–34: +25; 35–90: **−7**; over 90: −11; never paid: **−12** | A payment in the last month means the patient is in a monthly paying routine; missing one cycle (35+ days) is the clearest sign the routine stopped. |
| Payments in the last 90 days | 0–1: −8; 2–3: +15; 4+: **+45** | Several payments in a quarter = a habit, not a one-off. |
| Call channel | campaign **−24**; inbound and manual up | Patients who call in are often calling to pay; campaign calls often never reach an agent. |
| Newest account placed | 0–6 days: −3 to −15; **10–28 days: +2 to +5**; 40+ days: −5; 120+ days: −12 | Right after placement the statement has not arrived yet; payments cluster 2–4 weeks after placement; a debt left unpaid for months is unlikely to start now. |
| Size of the last payment | up to ~$20: +6; ~$20–85: +3; **over ~$1,000: −20** | A large lump sum usually paid most of the balance off; little is left to pay next month. |
| Age of the debt (first placement) | −4 to +9, small, uneven | A weak effect; treat as noise-level. |

**Post-call** adds the call outcome: **payment plan set up on the call +77 points** (a never-paid patient who promised and set
up a plan: 92%, against 28% with neither), promise to pay +8 (−4 without), not reaching an agent −5 on average. Payment recency is stronger after a call
(+38 for a payment in the last 12 days).

### 5.4 Typical patients (each profile is the median of a segment of the synthetic data, not a real patient)

| Patient | Score | P(pay in 30 days) | Pulls the score down (top 3) | Pushes it up (top 3) |
|---|---|---|---|---|
| A · steady payer (last paid 13 days ago, 3 payments in 90 days), campaign call | 544 | **82%** | campaign call (−24); first account placed 181 days ago (−2) | last payment 13 days ago (+28); 3 payments in 90 days (+20); last payment $32 (+8) |
| B · lapsed payer (last paid 124 days ago), campaign call | 475 | 30% | campaign call (−24); last payment 124 days ago (−10); 0 payments in 90 days (−8) | newest account placed 21 days ago (+4) |
| C · new account, never paid, campaign call | 471 | **26%** | campaign call (−24); never paid (−12); 0 payments in 90 days (−8) | newest account placed 15 days ago (+5) |
| D · the same patient, but they call in | 498 | **48%** | never paid (−12); 0 payments in 90 days (−8); first account placed 34 days ago (−2) | newest account placed 15 days ago (+5); inbound call (+3) |
| E · old debt (8 months), never paid, campaign call | 475 | 30% | campaign call (−24); never paid (−12); 0 payments in 90 days (−8) | newest account placed 20 days ago (+4); first account placed 246 days ago (+4) |
| *Post-call:* F · never paid, reached an agent, no promise, no plan | 473 | 28% | never paid (−12); 0 payments in 90 days (−8); no plan (−7) | newest account placed 14 days ago (+5); spoke with an agent (+2) |
| G · … promised to pay | 485 | 38% | never paid (−12); 0 payments in 90 days (−8); no plan (−7) | promised to pay (+8); newest account (+5); spoke with an agent (+2) |
| H · … **set up a payment plan** | 569 | **92%** | never paid (−12); 0 payments in 90 days (−8) | **payment plan (+77)**; promised to pay (+8); newest account (+5) |
| I · … did not reach an agent | 466 | 24% | never paid (−12); 0 payments in 90 days (−8); no plan (−7) | newest account placed 14 days ago (+5) |
| J · steady payer who promised to pay | 559 | 89% | no plan (−7); first account placed 164 days ago (−6) | last payment 12 days ago (+37); 3 payments in 90 days (+25); promised to pay (+8) |

C and D are the same patient: the call channel alone moves the probability from 26% to 48%. F to I are the same
never-paid patient after four different calls: a payment plan moves 28% to 92%; not reaching an agent lowers it to 24%
(not reaching an agent is −5 points on average, here just outside the top three).

**Reading a low score:** a low pre-call score almost always means *no recent payment* (never paid, or the monthly
routine broke 35+ days ago) on a *campaign call*. In the bottom fifth of the synthetic test scores (36% paid), the
biggest reason is the call channel for 54% and payment recency for 38%. **Reading a high score:** a payment in the last
month and several in the last quarter (top fifth: 94% paid; biggest reason payment recency 67%, payments in 90 days 33%);
after a call, a payment plan set up on the call (38% of the top fifth).

**On Salud's real calls (aggregates; scored by a model that never saw them):** never-paid patients predicted 38%, paid
34%; patients who paid before predicted 77%, paid 88%. In the lower half of real scores the main reason is the call
channel (14 calls) or payment recency (13); in the upper half, payment recency (15).

### 5.5 Insurance, balances and accounts

| Input | Synthetic AUC alone | Real AUC alone | Patients with any (syn / real) | Share of score movement if added |
|---|---|---|---|---|
| Insurance payments, last year (count / amount) | 0.54 / 0.54 | 0.53 / 0.52 | 17% / 14% | 1% / 1% |
| Adjustments, last year (count / amount) | 0.53 / 0.52 | 0.57 / 0.57 | 21% / 17% | 2% / 2% |
| Balance now | 0.53 | 0.52 | – | 2% |
| Number of accounts | 0.57 | 0.48 | – | 4% |
| Hospital / physician accounts | 0.57 / 0.55 | 0.52 / 0.46 | – | – |
| Days since discharge | 0.54 | 0.55 | – | – |

(0.5 = no information.) **Insurance activity barely changes whether the patient pays their own share**, in synthetic and
real data alike, and adding these fields lowers CV AUC by 0.003. A reasonable reading: an insurance payment or
contractual adjustment reduces *what* is owed, but the patient's decision to pay is driven by their own payment routine.
What Salud's tables do **not** contain — and what could matter — is the *state* of the insurance claim: still pending
(patients wait), denied (patient disputes), or adjudicated with a final patient responsibility. That is the first data to
add (section 6).

---

## 5b · What Salud's real calls say on their own (added 2026-11-30)

**Data:** 58 pre-call calls (56 patients, 50% paid) and 47 post-call calls (36% paid).

**Method:** each feature on its own (AUC with a 95% interval from resampling whole patients), pay rate by group (groups under 5
calls suppressed), and what the final model loses on the real calls when one input is shuffled. The models were trained on
synthetic data only. With about 60 tests, 2–3 "clear" results are expected by chance, so only patterns that repeat count.

**Clear on real data** (interval excludes 0.5):

| Signal | Real | Synthetic | Read |
|---|---|---|---|
| Any payment history (count, amount, last amount, share paid) | AUC 0.70–0.73 | 0.66–0.69 | **stronger in real** |
| Days since last payment | 0.28 (pays less the longer) | 0.32 | same |
| Paid in the last 35 days / never paid | 87% / 34% pay | 86% / 44% | same |
| Outbound campaign call | 0.31; **18% pay vs 63% when the patient called in** | 0.44 | **stronger in real** |
| Never paid: patient called in vs not | 0.67 | 0.54 | stronger in real |
| Never paid: older debt | 0.29 (older → less) | 0.46 | same direction, stronger in real |
| Never paid: more accounts | 0.31 (more → less) | 0.47 | same direction, stronger in real |

**Not distinguishable from no effect on real data** (intervals include 0.5):
- **Call outcomes:**
  - reached an agent: 43% vs 24% (synthetic 50% vs 33%);
  - promised to pay: 50% vs 31% (synthetic 59% vs 40%);
  - **payment plan: 60% vs 33%, on only 5 calls** (synthetic 93% vs 42%).
  - The gaps for agent and promise match the simulation. The plan's gap is much smaller, but 5 calls can't settle it.
- **Insurance payments, adjustments, balances, discharge date, talk time, sentiment, QA:** AUC 0.45–0.60.

**What the final model uses on the real calls** (AUC lost when one input is shuffled):
- **Pre-call:** payment recency 0.127 (clear) and call channel 0.092 (clear). Debt age 0.042 and every other input are within noise.
- **Post-call:** payment recency 0.126 (clear). Debt age 0.031, payment plan 0.027 and the rest are within noise.

**What this means:**
- **On Salud's own calls, two things predict payment:**
  - whether and how recently the patient paid;
  - whether the patient called in or was reached by a campaign.
- **Among never-paid patients**, an older debt and more accounts point to lower payment.
- **Nothing else is visible at this size.** That includes the call outcome, where the simulation gives the payment plan +77 points.
  Treat the post-call model's call-outcome weights as unconfirmed.
- **One input to watch:** within patients who paid before (17 calls), a larger last payment goes with *more* payment (0.73, interval
  0.50–0.93). That's the opposite of the model's −20 points for payments over about $1,000. It isn't clear yet, but it's worth checking
  first when more real data arrives.

## 6 · What Salud should do next

### 6.1 Use now

1. **Score with the final models** (monotone additive, 10 inputs each), shown as a **500-based score with the top three
   reasons** (section 5). Probabilities are calibrated: on the synthetic test split, predicted vs actual pay rates per
   band are 27% / 29% (20–35%), 45% / 47% (35–50%), 74% / 74% (65–80%), 90% / 93% (80%+).
2. **Always pass the call channel** (campaign / manual / inbound). For a campaign list, the scores are correctly lower;
   the order within the list is the same as without it.
3. **Keep the rule "paid before, most recent first" as the fallback and the benchmark.** The model beats it on real
   data (0.84 vs 0.72) but on 58 rows that difference is not yet certain.
4. **Use the post-call score to prioritise follow-ups**: a never-paid patient who set up a plan is ~92%; one who only
   promised is ~38%; one who did not reach an agent is ~24%.

### 6.2 Collect (in order of value)

| Data | Why | How much |
|---|---|---|
| **30-day payment outcome for every real call** (Salud already has the transactions) | removes the simulation gap; the real test becomes precise; the model can be trained on real data | **1,000 labeled calls → real AUC ±0.03**; 2,000 → ±0.02 (today, 58 → ±0.13). Training on real data alone reaches today's accuracy at ~1,000–1,500 patients and the plateau at ~6,000 |
| **Insurance claim status / stage** (pending, denied, adjudicated, patient-responsibility amount and date) | the most plausible missing reason for never-paid patients not paying yet | a field per account |
| **Contact history** (attempts, texts, emails, statements sent and dates) | the synthetic data has it, the real data does not; it showed signal in synthetic data but had to be excluded | per contact |
| **Payment plans and payments outside Salud** (e.g. hospital Epic plans) | today's history starts at placement with Salud | per account |
| Ability-to-pay proxies (income band, coverage type, financial-assistance eligibility) | worth only ~+0.01 in the simulation; useful for fairness and hardship routing more than for accuracy | optional |

### 6.3 When there is a lot of data

- **Retrain on real data, validate on real data.** Synthetic data then becomes a pre-training aid, not the source.
- **Move to a flexible gradient-boosted model** once there are 20,000+ labeled patients (it overtakes the additive model
  there: +0.006 pre-call, +0.005 post-call in the simulation), and keep the additive model for explanations or check that
  the two agree.
- **Recalibrate monthly** (the level of the score drifts first) and **watch for drift** with the real-vs-training check
  in the notebook (section 6.1; today 0.81).
- **Measure money, not AUC:** run the model order against the rule order on comparable call lists and compare dollars
  collected per call. A good ranking predicts who pays; only a test shows whether calling them first *changes* what is paid.
- **Learn what the call should do (uplift):** with varied call actions (plan offered or not, financial-assistance
  offered or not) recorded at scale, a model can estimate which action raises the chance of payment for which patient —
  the post-call model today only shows what goes with payment, not what causes it.

---

## 7 · How the results were checked

- **Three times, top to bottom on a fresh kernel** (the third also regenerating the 12 worlds from scratch): identical
  numbers in every logged run (`results.csv`), identical prediction files, identical learning curve (LightGBM with fixed
  seeds, `deterministic=True`; the generator is seeded).
- **Independent check script** (not the notebook): test AUC, Brier and the 95% interval recomputed from the saved
  predictions match the logged `FINAL` rows; exactly two `FINAL` rows (the test split was scored once per target);
  no forbidden or outcome column among the inputs or the engineered features; no real call or patient id in the
  committed files or the notebook outputs.
- **Five random seeds:** CV AUC spread 0.0006 (pre) / 0.0002 (post).
- **The generated worlds are faithful:** rebuilding the master world with the same code reproduces every model input of
  the master file exactly (8,749 calls).
- **Real data was used fairly:** only through the shared `real_eval` (no real row scored by a model trained on it), 12
  looks in total, never to choose features or settings (the choice was made on CV and was already final before the
  real check confirmed it was not worse).
- **The synthetic test split was touched once per target**, by `final_model`, after everything was chosen.

## 8 · Limits

- **The model was trained on a simulation** tuned to 55 statistics of Salud's 84 calls; the size of each effect is the
  simulation's. The directions of the payment-history effects are confirmed on real data; channel too (campaign calls to
  never-paid patients: 7% real vs 27% synthetic — real is even lower).
- **The real check is 58 / 47 rows** (±0.13), all from one afternoon (1 July 2026). It shows direction, not size.
- **Ranking is not causation.** A high score means "likely to pay"; it does not say a call changes that.
- **Sentiment and QA scores** in the synthetic data were drawn from the call outcome, so they cannot be judged here;
  they are not in the final models.
