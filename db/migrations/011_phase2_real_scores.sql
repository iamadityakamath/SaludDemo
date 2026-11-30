-- Payment propensity scores for Salud's real calls (Phase 2 final model), shown on the app's Payment Propensity page.
-- Written by `salud-propensity score-real` (applies only this file), read by the app. One scoring run = one row in
-- score_runs (model settings, checks, summary metrics); its per-call scores in real_call_scores. The newest run is
-- marked is_current. Real data: derived from Salud's redacted calls; never copy these rows into git or a public page.

CREATE SCHEMA IF NOT EXISTS phase2;
COMMENT ON SCHEMA phase2 IS 'Payment propensity (Phase 2): model scores for Salud''s real calls';

CREATE TABLE IF NOT EXISTS phase2.score_runs (
    run_id           text PRIMARY KEY,
    created_at       timestamptz NOT NULL DEFAULT now(),
    created_by       text,
    model            text NOT NULL,          -- e.g. 'monotone additive LightGBM (final analysis)'
    settings         jsonb NOT NULL,         -- features, hyperparameters, monotone directions, points scale
    checks           jsonb NOT NULL,         -- parity with the committed notebook predictions, data fingerprint
    metrics          jsonb NOT NULL,         -- real-call summary: AUC vs the rule, tiers, channel, counts
    is_current       boolean NOT NULL DEFAULT false
);
CREATE UNIQUE INDEX IF NOT EXISTS score_runs_one_current ON phase2.score_runs (is_current) WHERE is_current;

CREATE TABLE IF NOT EXISTS phase2.real_call_scores (
    run_id            text NOT NULL REFERENCES phase2.score_runs (run_id) ON DELETE CASCADE,
    call_id           text NOT NULL,         -- final.contact_history "salud_gphpvcontacthistoryId"
    target            text NOT NULL CHECK (target IN ('pre', 'post')),
    tcn_record_id     text,                  -- links to final.transcripts
    call_at           timestamp,
    channel           text,                  -- connection type as Salud records it
    history           text,                  -- 'never paid' / 'last paid N days ago'
    scored            boolean NOT NULL,
    not_scored_reason text,
    probability       double precision,      -- chance of a patient payment in the 30-day window
    score             integer,               -- 500 + points; 20 points double the odds
    tier              text,                  -- A+ (80%+), A, B, C, D, E (under 20%)
    points            jsonb,                 -- per reason: {points, text} (exact: the model is additive)
    reasons_down      jsonb,                 -- top reasons lowering the score: [{reason, text, points}]
    reasons_up        jsonb,                 -- top reasons raising it
    outcome_known     boolean NOT NULL,      -- the patient has account data and the full 30 days are in the data
    paid              boolean,               -- the outcome (NULL when unknown)
    rule_score        double precision,      -- the rule "paid before, most recent first", for comparison
    PRIMARY KEY (run_id, call_id, target)
);
