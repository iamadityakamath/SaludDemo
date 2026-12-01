-- Every model's score for Salud's real calls, for the app's "Compare models" view: the final models and the five team
-- families' final models (their ONNX files in the Salud package), one row per call, target and model. Written by
-- `salud-propensity score-real` with the run's final-model scores (phase2.real_call_scores); the per-model summary is in
-- phase2.score_runs.metrics -> 'models'. Real data: never copy these rows into git or a public page.

CREATE TABLE IF NOT EXISTS phase2.real_call_model_scores (
    run_id      text NOT NULL REFERENCES phase2.score_runs (run_id) ON DELETE CASCADE,
    call_id     text NOT NULL,
    target      text NOT NULL CHECK (target IN ('pre', 'post')),
    model       text NOT NULL,              -- 'final' or a team family: logistic_regression, decision_tree, …
    probability double precision NOT NULL,
    tier        text NOT NULL,
    PRIMARY KEY (run_id, call_id, target, model)
);
