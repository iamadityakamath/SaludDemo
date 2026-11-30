# Final model and final analysis

The step after the six model-family tasks: what makes the propensity models more accurate, what more data would do, and
why a patient gets a low or high score. **Findings: [`Phase 2/progress/final-analysis.md`](../../progress/final-analysis.md).**

| File | What it is |
|---|---|
| `final_model.ipynb` | all experiments, the final models and the explanations; runs top to bottom on a fresh kernel in about 20 minutes (outputs stripped on commit) |
| `results.csv` | every run, in the shared format (248 rows, two `FINAL` rows) |
| `synthetic_predictions_pre.csv`, `synthetic_predictions_post.csv` | the final models' out-of-fold and synthetic-test predictions (synthetic rows only) |
| `learning_curve.csv` | AUC by training size and model on 12 generated worlds, with and without the hidden traits |
| `figures/learning_curve.png` | the learning curves |
| `figures/shapes_pre.png`, `figures/shapes_post.png` | the points each input adds to the score |
| `report.md` | the short report in the task-file template |

Same shared evaluation code as the six task files (`FAMILY = "final_model"`). The data file stays in the repository root;
the generated worlds go to `Phase 2/data/learning_curve_worlds/` and the real-row predictions to
`Phase 2/reports/tasks/final_model/` (both gitignored).
