import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { PropensityCall, PropensityStory, StoryEvent } from "../api/types";
import { useApi } from "../api/useApi";

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
const money = (v: number) => `$${v.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
const signed = (v: number) => (v > 0 ? `+${v}` : `${v}`.replace("-", "−"));
const daysAgo = (d: number | null) => (d === null ? "—" : d === 0 ? "on the call day" : `${d} day${d === 1 ? "" : "s"} before the call`);
const CALL_REASONS = ["Reached an agent", "Promised to pay on the call", "Payment plan set up on the call"];

/** A real call told as a story: the patient, their payments, the score before the call, the call, the score after it. */
export function PatientStory({ calls, label, present }: { calls: PropensityCall[]; label: Map<string, string>; present: boolean }) {
  const pre = useMemo(() => calls.filter((c) => c.target === "pre" && c.scored), [calls]);
  const post = useMemo(() => new Map(calls.filter((c) => c.target === "post" && c.scored).map((c) => [c.call_id, c])), [calls]);
  const featured = useMemo(() => pickFeatured(pre, post), [pre, post]);
  const [id, setId] = useState<string>(featured[0]?.id ?? pre[0]?.call_id ?? "");
  const s = useApi(() => (id ? api.propensityStory(id) : Promise.reject(new Error("no call"))), [id]);

  return (
    <div className="ps">
      <div className="ps-pick">
        <span className="ps-pick-k">Examples</span>
        {featured.map((f) => (
          <button key={f.id} className={f.id === id ? "ps-feat on" : "ps-feat"} onClick={() => setId(f.id)}>{f.title}</button>
        ))}
        <select className="ps-select" value={id} onChange={(e) => setId(e.target.value)} aria-label="Choose a call">
          {pre.map((c) => <option key={c.call_id} value={c.call_id}>{label.get(c.call_id)} · {c.history} · {pct(c.probability)}</option>)}
        </select>
      </div>
      {s.loading && <p className="lead"><span className="spin" />Loading the story…</p>}
      {s.error && <p className="error">Couldn't load: {s.error}</p>}
      {s.data && <Story d={s.data} name={label.get(id) ?? "This call"} present={present} />}
    </div>
  );
}

function Story({ d, name, present }: { d: PropensityStory; name: string; present: boolean }) {
  const p = d.patient, pre = d.scores.pre, post = d.scores.post;
  const when = present || !d.call.at ? "" : ` · ${new Date(d.call.at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}`;
  return (
    <div className="ps-steps">
      <Step n={1} title="Who the patient is">
        <div className="ps-facts">
          <Fact k="Accounts" v={`${p.accounts}`} s={`${p.hospital_accounts} hospital · ${p.physician_accounts} physician`} />
          <Fact k="Balance placed with Salud" v={money(p.balance_placed)} />
          <Fact k="First account placed" v={daysAgo(p.first_placed_days)} />
          <Fact k="Newest account placed" v={daysAgo(p.newest_placed_days)} />
        </div>
      </Step>

      <Step n={2} title="Their payment history">
        <p className="ps-sum">{p.payments_before === 0
          ? "No patient payment before this call."
          : `${p.payments_before} patient payment${p.payments_before === 1 ? "" : "s"} before this call (${money(p.paid_before)}); the last one ${daysAgo(p.last_payment_days)}; ${p.payments_90d} in the 90 days before.`}
          {p.insurance_payments_before + p.adjustments_before > 0 &&
            ` Insurance: ${p.insurance_payments_before} payment${p.insurance_payments_before === 1 ? "" : "s"} and ${p.adjustments_before} adjustment${p.adjustments_before === 1 ? "" : "s"}.`}</p>
        <Timeline events={d.events} present={present} />
      </Step>

      <Step n={3} title="Before the call: the score">
        {pre && <ScoreBlock c={pre} caption="Chance of a patient payment from the call day to 30 days after" />}
      </Step>

      <Step n={4} title={`The call${when}`}>
        <div className="ps-facts">
          <Fact k="How it happened" v={d.call.channel ?? "—"} />
          <Fact k="Reached" v={d.call.disposition ?? "—"} />
          <Fact k="Result" v={d.call.result ?? "No result recorded"} />
          <Fact k="Talk time" v={d.call.talk_seconds ? `${Math.round(d.call.talk_seconds / 60)} min` : "—"} />
        </div>
        {d.call.actions.length > 0 && <div className="ps-actions">{d.call.actions.map((a) => <span key={a} className="ps-action">{a}</span>)}</div>}
        {d.call.ai_summary && <blockquote className="ps-ai"><span className="tag">AI summary</span> {d.call.ai_summary}</blockquote>}
      </Step>

      <Step n={5} title="After the call: how the call changed the score">
        {post && pre ? <Bridge pre={pre} post={post} /> : (
          <p className="ps-sum">{(d.call.paid_on_call ?? 0) > 0 || (d.call.result ?? "").startsWith("Paid")
            ? "The patient paid during this call, so there is no after-call score: the after-call model is for calls that ended without a payment."
            : "There is no after-call score for this call."}</p>)}
      </Step>

      <Step n={6} title="What actually happened">
        <Outcome d={d} name={name} />
      </Step>

      {d.model_scores.length > 0 && (
        <Step n={7} title="What every model said">
          <AllModels rows={d.model_scores} />
        </Step>)}
    </div>
  );
}

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="ps-step">
      <div className="ps-n">{n}</div>
      <div className="ps-body"><h3>{title}</h3>{children}</div>
    </section>
  );
}

function Fact({ k, v, s }: { k: string; v: string; s?: string }) {
  return <div className="ps-fact"><div className="k">{k}</div><div className="v">{v}</div>{s && <div className="s">{s}</div>}</div>;
}

function ScoreBlock({ c, caption }: { c: PropensityCall; caption: string }) {
  return (
    <div className="ps-score">
      <div className="ps-big"><b>{pct(c.probability)}</b><span>{caption}</span><span className="ps-meta">score {c.score} · band {c.tier}</span></div>
      <div className="ps-why">
        {(c.reasons_down ?? []).map((r) => <span key={r.reason} className="pp-chip down">{r.text} <b>{signed(r.points)}</b></span>)}
        {(c.reasons_up ?? []).map((r) => <span key={r.reason} className="pp-chip up">{r.text} <b>{signed(r.points)}</b></span>)}
      </div>
    </div>
  );
}

/** The points that move the score from before the call to after it (the scores are sums of points, so the steps add up). */
function Bridge({ pre, post }: { pre: PropensityCall; post: PropensityCall }) {
  const pp = post.points ?? {}, bp = pre.points ?? {};
  const channel = bp["Call channel"]?.points ?? 0;
  const callSteps = CALL_REASONS.filter((k) => pp[k]).map((k) => ({ label: `On the call: ${pp[k].text}`, delta: pp[k].points }));
  const callSum = callSteps.reduce((a, b) => a + b.delta, 0);
  const history = (post.score ?? 0) - (pre.score ?? 0) + channel - callSum;
  const steps = [
    { label: "How the call came about no longer counts", delta: -channel },
    { label: "Payment history, weighed by the after-call model", delta: history },
    ...callSteps,
  ];
  let run = pre.score ?? 500;
  const rows = steps.map((st) => { const from = run; run += st.delta; return { ...st, from, to: run }; });
  const vals = [pre.score ?? 500, post.score ?? 500, ...rows.map((r) => r.to)];
  const lo = Math.min(...vals) - 8, hi = Math.max(...vals) + 8;
  const x = (v: number) => ((v - lo) / (hi - lo)) * 100;
  return (
    <div className="ps-bridge">
      <BridgeRow label="Before the call" sub={`${pct(pre.probability)} chance`} end at={x(pre.score ?? 500)} value={`${pre.score}`} />
      {rows.map((r) => (
        <BridgeRow key={r.label} label={r.label} left={x(Math.min(r.from, r.to))} width={Math.abs(x(r.to) - x(r.from))}
          neg={r.delta < 0} value={signed(Math.round(r.delta))} />
      ))}
      <BridgeRow label="After the call" sub={`${pct(post.probability)} chance`} end at={x(post.score ?? 500)} value={`${post.score}`} strong />
      <p className="reason">Points: 500 is even odds and 20 points double the odds. The after-call model is a separate model: it no longer uses how the
        call came about, weighs the history a little differently, and adds what happened on the call.</p>
    </div>
  );
}

function BridgeRow({ label, sub, left, width, at, neg, end, strong, value }: {
  label: string; sub?: string; left?: number; width?: number; at?: number; neg?: boolean; end?: boolean; strong?: boolean; value: string }) {
  return (
    <div className={strong ? "ps-brow strong" : "ps-brow"}>
      <div className="ps-blabel">{label}{sub && <em> · {sub}</em>}</div>
      <div className="ps-btrack">
        {end ? <span className="ps-bend" style={{ left: `${at}%` }} />
          : <span className={neg ? "ps-bbar neg" : "ps-bbar pos"} style={{ left: `${left}%`, width: `${Math.max(width ?? 0, 0.6)}%` }} />}
      </div>
      <div className={end ? "ps-bval" : neg ? "ps-bval neg" : "ps-bval pos"}>{value}</div>
    </div>
  );
}

function Outcome({ d, name }: { d: PropensityStory; name: string }) {
  const pre = d.scores.pre;
  if (!pre || pre.paid === null) return <p className="ps-sum">The 30 days after this call run past the data Salud sent, so the outcome isn't known yet.</p>;
  const day = d.patient.first_payment_after_day;
  return (
    <div className={pre.paid ? "ps-result paid" : "ps-result notpaid"}>
      <b>{pre.paid ? "✓ Paid" : "✗ Didn't pay within 30 days"}</b>
      <span>{pre.paid
        ? `${name}: the first patient payment came ${day === 0 ? "on the call day" : `${day} day${day === 1 ? "" : "s"} after the call`}.`
        : `${name}: no patient payment in the 30 days after the call.`}
        {" "}The model said {pct(pre.probability)} before the call{d.scores.post ? ` and ${pct(d.scores.post.probability)} after it` : ""}.</span>
    </div>
  );
}

/** Payments and placements on a line of days, with the call at day 0 and the 30-day window after it. */
function Timeline({ events, present }: { events: StoryEvent[]; present: boolean }) {
  const W = 1000, H = 150, padL = 20, padR = 20;
  const first = Math.min(-30, ...events.map((e) => e.day));
  const lo = Math.max(first, -400) - 5, hi = 32;
  const x = (d: number) => padL + ((Math.max(d, lo) - lo) / (hi - lo)) * (W - padL - padR);
  const rowY: Record<StoryEvent["kind"], number> = { placement: 34, patient_payment: 66, insurance_payment: 96, adjustment: 122 };
  const ticks = [-360, -270, -180, -90, -30, 0, 30].filter((t) => t >= lo && t <= hi);
  const maxPay = Math.max(1, ...events.filter((e) => e.kind === "patient_payment").map((e) => e.amount));
  return (
    <div className="ps-tl">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Payment history before and after the call">
        <rect x={x(0)} y={14} width={x(30) - x(0)} height={H - 34} className="ps-win" />
        <text x={x(15)} y={11} textAnchor="middle" className="ps-tlt">30 days after</text>
        {Object.entries(rowY).map(([k, y]) => <line key={k} x1={padL} x2={W - padR} y1={y} y2={y} className="ps-grid" />)}
        <line x1={x(0)} x2={x(0)} y1={14} y2={H - 20} className="ps-call" />
        {ticks.map((t) => <text key={t} x={x(t)} y={H - 4} textAnchor="middle" className="ps-tick">{t === 0 ? "call" : t > 0 ? `+${t}` : `${t}`}</text>)}
        {events.map((e, i) => {
          const cx = x(e.day), cy = rowY[e.kind];
          const tip = `${e.label}${e.amount ? `: ${money(e.amount)}` : ""} · ${e.day === 0 ? "call day" : e.day < 0 ? `${-e.day} days before` : `${e.day} days after`}${!present && e.date ? ` (${e.date.slice(0, 10)})` : ""}`;
          if (e.kind === "placement") return <path key={i} d={`M${cx} ${cy - 7}l7 12h-14z`} className="ps-mk place"><title>{tip}</title></path>;
          const r = e.kind === "patient_payment" ? 4 + 6 * Math.sqrt(e.amount / maxPay) : 4;
          return <circle key={i} cx={cx} cy={cy} r={r} className={`ps-mk ${e.kind}`}><title>{tip}</title></circle>;
        })}
      </svg>
      <div className="ps-legend">
        <span className="place">Account placed</span><span className="patient_payment">Patient payment (size = amount)</span>
        <span className="insurance_payment">Insurance payment</span><span className="adjustment">Adjustment</span>
        <span className="muted">Days from the call · history older than 400 days is drawn at the left edge</span>
      </div>
    </div>
  );
}

function pickFeatured(pre: PropensityCall[], post: Map<string, PropensityCall>) {
  const out: { id: string; title: string }[] = [];
  const add = (c: PropensityCall | undefined, title: string) => { if (c && !out.some((o) => o.id === c.call_id)) out.push({ id: c.call_id, title }); };
  const byDesc = (f: (c: PropensityCall) => number) => (a: PropensityCall, b: PropensityCall) => f(b) - f(a);
  const jump = (c: PropensityCall) => (post.get(c.call_id)?.score ?? -1e9) - (c.score ?? 0);
  add([...pre].filter((c) => (post.get(c.call_id)?.points?.["Payment plan set up on the call"]?.points ?? 0) > 0).sort(byDesc(jump))[0], "A payment plan on the call");
  add([...pre].sort(byDesc((c) => c.probability ?? 0))[0], "A steady payer");
  add(pre.filter((c) => c.history === "never paid" && (c.channel ?? "").includes("Campaign")).sort(byDesc((c) => c.probability ?? 0))[0], "Never paid, campaign call");
  add(pre.filter((c) => c.history === "never paid" && c.paid === true).sort(byDesc((c) => c.probability ?? 0))[0], "Never paid, then paid");
  add(pre.filter((c) => c.paid === false).sort(byDesc((c) => c.probability ?? 0))[0], "High score, didn't pay");
  add([...pre].filter((c) => post.has(c.call_id)).sort((a, b) => jump(a) - jump(b))[0], "The call lowered the score");
  return out;
}

const MODEL_NAMES: Record<string, string> = {
  final: "Final model", logistic_regression: "Logistic regression", decision_tree: "Decision tree",
  random_forest: "Random forest", gradient_boosting: "Gradient boosting", other_models: "kNN / neural network",
};
const REAL_TRAINED = new Set(["pre:logistic_regression", "pre:random_forest", "post:random_forest"]);

/** This call's chance of paying under each model, before and after the call. */
function AllModels({ rows }: { rows: PropensityStory["model_scores"] }) {
  const order = Object.keys(MODEL_NAMES);
  const get = (t: string, m: string) => rows.find((r) => r.target === t && r.model === m);
  const hasPost = rows.some((r) => r.target === "post");
  const pre = rows.filter((r) => r.target === "pre").map((r) => r.probability);
  const spread = pre.length ? Math.max(...pre) - Math.min(...pre) : 0;
  return (
    <>
      <p className="ps-sum">The same call scored by the final model and the five models the team built.
        {pre.length > 1 && (spread < 0.15 ? " They broadly agree on this patient." : ` They disagree by up to ${Math.round(spread * 100)} points before the call.`)}</p>
      <table className="table cm-mini">
        <thead><tr><th>Model</th><th className="r">Before the call</th>{hasPost && <th className="r">After the call</th>}</tr></thead>
        <tbody>
          {order.filter((m) => get("pre", m) || get("post", m)).map((m) => (
            <tr key={m} className={m === "final" ? "cm-final" : ""}>
              <td>{MODEL_NAMES[m]}</td>
              {(hasPost ? ["pre", "post"] : ["pre"]).map((t) => {
                const r = get(t, m);
                return <td key={t} className="r">{r ? <><span className="cm-bar"><span style={{ width: `${r.probability * 100}%` }} /></span>
                  {pct(r.probability)} <span className="cm-tier">{r.tier}</span>{REAL_TRAINED.has(`${t}:${m}`) && <sup title="Trained with these real calls">*</sup>}</> : "—"}</td>;
              })}
            </tr>))}
        </tbody>
      </table>
      <p className="reason"><sup>*</sup> trained with Salud's real calls, including this one. Only the final model explains its score (steps 3 and 5).</p>
    </>
  );
}
