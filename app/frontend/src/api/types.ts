// Mirrors the backend responses (app/backend/salud_app/routers). Keep the two in step.

export type CallStatus = "done" | "processing" | "incomplete";

export interface CallRow {
  call_id: string;
  source: "new" | "real" | "salud" | "synthetic";   // salud = Salud's final-package calls
  file_id: string;
  added_by: string | null;
  added_at: string | null;
  analyzed: boolean;
  scored: boolean;
  end_label: string | null;
  status: CallStatus;
}

export interface CallList {
  me: string;
  website: boolean;
  llm: boolean;
  items: string[];
  definitions: Record<string, string>;
  calls: CallRow[];
}

export interface TranscriptTurn { n: number; speaker: string; text: string }
export interface Transcript { text: string; turns: TranscriptTurn[] }

export interface Evidence { turn: number; quote: string }

export interface Analysis {
  none?: boolean;
  checklist?: Record<string, { answer: string | null; reason?: string; evidence?: Evidence[] }>;
  sentiment?: { label: string | null; evidence?: Evidence[] };
  outcome?: { label: string | null; evidence?: Evidence[] };
  summary?: string;
  coaching?: { item: string; tip: string; turn: number | null }[];
  model?: string;
}

// Call-level summary: caller_* and agent_* numbers (see sentiment/scoring.py).
export interface SentimentCall {
  call_turns: number;
  caller_turns: number;
  caller_overall: number;
  caller_label: string;
  caller_start: number;
  caller_end: number;
  caller_shift: number;
  caller_end_label: string;
  caller_min_score: number;
  caller_min_turn: number;
  caller_max_score: number;
  caller_max_turn: number;
  [k: string]: number | string;
}

export interface Sentiment {
  none?: boolean;
  model?: string;
  call?: SentimentCall;
  turns?: { turn: number; role: string; score: number; magnitude: number; label: string }[];
}

export interface CallResult { sentiment: Sentiment; analysis: Analysis; notes: string[] }

export interface Health { status: "ok" | "degraded"; database: boolean; phase2_master_file: boolean }

export interface Phase2Part {
  data_type: string; split: string; calls: number; patients: number; usable: number;
  pay_rate_pre_call: number | null; pay_rate_post_call: number | null;
}

export interface Phase2Summary {
  available: boolean;
  rows: number;
  by_part: Phase2Part[];
  date_range: { first_call?: string | null; last_call?: string | null };
  feature_sets: Record<string, Record<string, string[]>>;
}

/** Payment propensity: the final models' scores for Salud's real calls (GET /api/phase2/scores). */
export type Target = "pre" | "post";
export interface Reason { reason: string; text: string; points: number }
export interface PropensityCall {
  call_id: string; target: Target; tcn_record_id: string | null; call_at: string | null; channel: string | null;
  history: string; scored: boolean; not_scored_reason: string | null; probability: number | null; score: number | null;
  tier: string | null; points: Record<string, { points: number; text: string }> | null; reasons_down: Reason[] | null; reasons_up: Reason[] | null;
  outcome_known: boolean; paid: boolean | null; rule_score: number;
}
export interface AucCI { auc: number; low: number; high: number }
export interface TargetMetrics {
  scored: number; not_scored: number; with_outcome: number; pay_rate: number; mean_probability: number;
  model_auc: AucCI; rule_auc: AucCI; fair_real_auc_notebook: number; synthetic_test_auc: number; synthetic_test_ci: [number, number];
  by_third: { group: string; calls: number; model_pay_rate: number; rule_pay_rate: number }[];
  by_tier: { tier: string; calls: number; mean_probability: number; pay_rate: number }[];
  by_channel: { channel: string; calls: number; mean_probability: number; pay_rate: number }[];
}
export interface ModelSummary {
  model: string; name: string; owner: string; description: string; trained_with_real_calls: boolean; real_data_weight?: number;
  fair_real_auc: number; fair_real_auc_fold_sd?: number; synthetic_test_auc: number; synthetic_test_ci?: [number, number];
  test_brier?: number; test_calib_slope?: number; real_auc_all_calls: AucCI; real_brier_all_calls?: number;
  mean_probability?: number; pay_rate?: number; top_third_pay_rate?: number; bottom_third_pay_rate?: number;
  explains_scores?: boolean; calls?: number; calls_with_outcome?: number;
}
export interface PropensityRun {
  run_id: string; created_at: string; created_by: string | null; model: string;
  settings: Record<string, unknown>; checks: Record<string, number | string>;
  metrics: { pre: TargetMetrics; post: TargetMetrics; counts: { real_calls: number; patients: number };
    models?: { pre: ModelSummary[]; post: ModelSummary[] } };
}
export interface PropensityScores { available: boolean; reason: string | null; run: PropensityRun; calls: PropensityCall[] }

/** One real call as a story (GET /api/phase2/story?call_id=…). Day offsets are calendar days from the call day. */
export interface StoryEvent { day: number; date: string | null; kind: "placement" | "patient_payment" | "insurance_payment" | "adjustment"; label: string; amount: number }
export interface PropensityStory {
  call: { at: string | null; channel: string | null; contact_type: string | null; disposition: string | null; result: string | null;
    actions: string[]; paid_on_call: number | null; talk_seconds: number | null; asked_fa: string | null; transferred_to: string | null;
    ai_summary: string | null; ai_outcome: string | null };
  patient: { accounts: number; hospital_accounts: number; physician_accounts: number; balance_placed: number;
    first_placed_days: number | null; newest_placed_days: number | null; payments_before: number; paid_before: number;
    payments_90d: number; last_payment_days: number | null; insurance_payments_before: number; adjustments_before: number;
    first_payment_after_day: number | null };
  events: StoryEvent[];
  scores: { pre: PropensityCall | null; post: PropensityCall | null };
  model_scores: { target: Target; model: string; probability: number; tier: string }[];
}

/** The live-demo page (GET /api/phase2/demo?call_id=…): no dates, IDs or transcripts. */
export interface DemoScore {
  score: number; probability: number; tier: string; band_range: string; base: number;
  points: Record<string, { points: number; text: string }>; reasons_down: Reason[] | null; reasons_up: Reason[] | null;
  outcome_known: boolean; paid: boolean | null;
}
export interface DemoPick { call_id: string; label: string; history: string; channel: string; pre: number; post: number | null;
  patient: string | null; patient_calls: number }
export interface DemoPatientCall { call_id: string; label: string; when: string; current: boolean; channel: string; pre: number; post: number | null; paid: boolean | null }
export interface PropensityDemo {
  available: boolean; reason: string | null;
  calls: DemoPick[]; examples: { call_id: string; title: string }[];
  headline: Partial<Record<Target, { model_auc: number; rule_auc: number; with_outcome: number }>>;
  current: {
    call_id: string; label: string; history: string; patient_label: string | null; patient_calls: DemoPatientCall[];
    patient: PropensityStory["patient"];
    events: Omit<StoryEvent, "date">[];
    call: { channel: string | null; channel_short: string; contact_type: string | null; reached: string | null; result: string | null;
      actions: string[]; paid_on_call: number | null; talk_seconds: number | null; asked_fa: string | null;
      ai_summary: string | null; ai_outcome: string | null; dashboard_id: string | null };
    pre: DemoScore | null; post: DemoScore | null; no_post_reason: string | null;
    outcome: { known: boolean; paid: boolean | null; first_payment_after_day: number | null };
  };
}
