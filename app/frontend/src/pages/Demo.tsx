import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { DemoScore, PropensityDemo } from "../api/types";
import { useApi } from "../api/useApi";
import { AppHeader } from "../components/AppHeader";
import { SITE } from "../App";
import "./demo.css";

/** Live demo: one real call on one screen. The patient, the score before the call, the call, the score after it, and
 * (on request) what happened. Hover or click a score to see the points behind it. No dates, IDs or transcripts. */

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
const money = (v: number) => `$${v.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
const signed = (v: number) => (v > 0 ? `+${v}` : v < 0 ? `−${-v}` : "0");
const ago = (d: number | null) => (d === null ? "—" : d === 0 ? "on the call day" : `${d} day${d === 1 ? "" : "s"} before`);
const tierClass = (t: string | null | undefined) => (t ?? "").replace("+", "p");
// inputs that come from the call itself, not the payment history (marked in the breakdown)
const CALL_INPUTS = new Set(["Call channel", "Reached an agent", "Promised to pay on the call", "Payment plan set up on the call"]);

type Current = PropensityDemo["current"];

export function Demo() {
  const [id, setId] = useState<string | undefined>(undefined);
  const [revealed, setRevealed] = useState(false);
  const d = useApi(() => api.propensityDemo(id), [id]);
  const data = d.data?.available ? d.data : null;
  const cur = data?.current;
  const order = useMemo(() => data?.calls.map((c) => c.call_id) ?? [], [data]);
  const at = cur ? order.indexOf(cur.call_id) : -1;

  const go = useCallback((callId: string) => { setRevealed(false); setId(callId); }, []);
  const step = useCallback((by: number) => {
    if (at < 0 || !order.length) return;
    go(order[(at + by + order.length) % order.length]);
  }, [at, order, go]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el && (el.tagName === "SELECT" || el.tagName === "INPUT" || el.tagName === "TEXTAREA")) return;
      if (e.key === "ArrowRight") step(1);
      else if (e.key === "ArrowLeft") step(-1);
      else if (e.key.toLowerCase() === "r") setRevealed((r) => !r);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step]);

  return (
    <div className="page-shell dm">
      <AppHeader title="Payment Propensity · Live demo" sub="One of Salud's real calls, before and after" />
      <main className="dm-page">
        {d.error && <p className="error">Couldn't load: {d.error}</p>}
        {d.data && !d.data.available && <p className="lead">{d.data.reason}</p>}
        {!d.data && d.loading && <p className="lead"><span className="spin" />Loading…</p>}
        {data && cur && (
          <>
            <div className="dm-bar">
              <div className="dm-examples">
                {data.examples.map((x) => (
                  <button key={x.call_id} className={x.call_id === cur.call_id ? "dm-ex on" : "dm-ex"} onClick={() => go(x.call_id)}>{x.title}</button>
                ))}
              </div>
              <div className="dm-nav">
                <button className="dm-arrow" onClick={() => step(-1)} aria-label="Previous call">←</button>
                <select value={cur.call_id} onChange={(e) => go(e.target.value)} aria-label="Choose a call">
                  {data.calls.some((c) => c.patient_calls > 1) && (
                    <optgroup label="Patients with several calls">
                      {data.calls.filter((c) => c.patient_calls > 1).sort((a, b) => (a.patient ?? "").localeCompare(b.patient ?? "", undefined, { numeric: true }))
                        .map((c) => <option key={"p" + c.call_id} value={c.call_id}>{c.patient} · {c.label} · {pct(c.pre)}{c.post !== null ? ` → ${pct(c.post)}` : ""}</option>)}
                    </optgroup>)}
                  <optgroup label="Every scored call, highest before-call chance first">
                    {data.calls.map((c) => (
                      <option key={c.call_id} value={c.call_id}>{c.label} · {c.history} · {c.channel} · {pct(c.pre)}{c.post !== null ? ` → ${pct(c.post)}` : ""}{c.patient_calls > 1 ? ` · ${c.patient}, ${c.patient_calls} calls` : ""}</option>
                    ))}
                  </optgroup>
                </select>
                <button className="dm-arrow" onClick={() => step(1)} aria-label="Next call">→</button>
                {d.loading && <span className="spin" />}
              </div>
            </div>

            <h2 className="dm-title">{cur.label} <span>· {cur.patient_label ? `${cur.patient_label} · ` : ""}{at + 1} of {order.length} scored real calls · {cur.history}</span></h2>

            {cur.patient_calls.length > 1 && <PatientCalls cur={cur} revealed={revealed} onPick={go} />}

            <Patient cur={cur} revealed={revealed} />

            <div className="dm-flow">
              <ScoreCard kind="pre" s={cur.pre} title="Before the call" q="Will this patient pay within 30 days of the call day?" />
              <CallCard cur={cur} />
              {cur.post ? <ScoreCard kind="post" s={cur.post} before={cur.pre} title="After the call" q="The call ended without a payment: will they pay in the next 30 days?" />
                : <div className="dm-card dm-none"><div className="dm-kicker">After the call</div>
                  <p className="dm-nopost">No after-call score</p>
                  <p>{cur.no_post_reason ? cur.no_post_reason[0].toUpperCase() + cur.no_post_reason.slice(1).replace(/\.?$/, ".") : ""} The after-call
                    model is only for calls that end without a payment.</p></div>}
            </div>

            <Outcome cur={cur} revealed={revealed} onReveal={() => setRevealed(true)} />

            <p className="dm-foot">
              {data.headline.pre && <>On Salud's {data.headline.pre.with_outcome} real calls with a known outcome, the before-call model ranks payers
                at {data.headline.pre.model_auc.toFixed(2)} against {data.headline.pre.rule_auc.toFixed(2)} for the rule "paid before, most recent first". </>}
              Score = starting point + points from each input; 500 = even odds, every 20 points doubles the odds.
              <span className="dm-keys">← → step through calls · R reveals the outcome · hover or click a score for its reasons</span>
            </p>
          </>
        )}
      </main>
    </div>
  );
}

/** Every scored call of this patient in time order; click one to open it. */
function PatientCalls({ cur, revealed, onPick }: { cur: Current; revealed: boolean; onPick: (id: string) => void }) {
  return (
    <section className="dm-card dm-pcalls">
      <div className="dm-kicker">{cur.patient_label} · {cur.patient_calls.length} scored calls</div>
      <div className="dm-pcrow">
        {cur.patient_calls.map((p, i) => (
          <div key={p.call_id} className="dm-pcwrap">
            {i > 0 && <span className="dm-pcarrow" aria-hidden>→</span>}
            <button className={p.current ? "dm-pc on" : "dm-pc"} disabled={p.current} onClick={() => onPick(p.call_id)}
              title={p.current ? "The call shown below" : `Open ${p.label}`}>
              <span className="dm-pc-when">{p.when}</span>
              <b>{p.label}</b> <span className="dm-pc-ch">{p.channel}</span>
              <span className="dm-pc-sc">{pct(p.pre)}{p.post !== null ? <> → {pct(p.post)}</> : null}</span>
              <span className={`dm-pc-out ${!revealed ? "" : p.paid === true ? "paid" : p.paid === false ? "notpaid" : ""}`}>
                {!revealed ? "Outcome hidden" : p.paid === true ? "✓ Paid" : p.paid === false ? "✗ Didn't pay" : "Not known yet"}</span>
            </button>
          </div>
        ))}
      </div>
      <p className="dm-pcnote">Each call is scored on its own, with what was known at that moment: a later call sees everything before it.</p>
    </section>
  );
}

function Fact({ k, v, s }: { k: string; v: string; s?: string }) {
  return <div className="dm-fact"><div className="k">{k}</div><div className="v">{v}</div>{s && <div className="s">{s}</div>}</div>;
}

function Patient({ cur, revealed }: { cur: Current; revealed: boolean }) {
  const p = cur.patient;
  return (
    <section className="dm-card dm-patient">
      <div className="dm-kicker">The patient, as of the call</div>
      <div className="dm-pgrid">
        <div className="dm-facts">
          <Fact k="Accounts with Salud" v={`${p.accounts}`} s={`${p.hospital_accounts} hospital · ${p.physician_accounts} physician`} />
          <Fact k="Balance placed" v={money(p.balance_placed)} />
          <Fact k="Oldest account" v={p.first_placed_days === null ? "—" : `${p.first_placed_days} days`} s="placed before the call" />
          <Fact k="Newest account" v={p.newest_placed_days === null ? "—" : `${p.newest_placed_days} days`} s="placed before the call" />
          <Fact k="Patient payments before" v={p.payments_before ? `${p.payments_before}` : "None"} s={p.payments_before ? `${money(p.paid_before)} in total` : "never paid"} />
          <Fact k="Last payment" v={p.last_payment_days === null ? "—" : ago(p.last_payment_days)} s={`${p.payments_90d} in the last 90 days`} />
        </div>
        <Timeline events={cur.events} revealed={revealed} />
      </div>
    </section>
  );
}

/** Payments and placements by day, the call at 0. The 30 days after stay hidden until the outcome is revealed.
 * Moving the pointer anywhere over it snaps to the nearest day with activity and lists everything on that day, instantly. */
function Timeline({ events, revealed }: { events: Current["events"]; revealed: boolean }) {
  const W = 640, H = 118, L = 12, R = 12;
  const [hot, setHot] = useState<number | null>(null);          // the day under the pointer
  useEffect(() => setHot(null), [events, revealed]);
  const shown = events.filter((e) => revealed || e.day < 0);
  const lo = Math.max(Math.min(-60, ...events.map((e) => e.day)), -365) - 4, hi = 32;
  const x = (day: number) => L + ((Math.max(day, lo) - lo) / (hi - lo)) * (W - L - R);
  const y = { placement: 22, patient_payment: 52, insurance_payment: 78, adjustment: 78 } as const;
  const maxPay = Math.max(1, ...events.filter((e) => e.kind === "patient_payment").map((e) => e.amount));
  const ticks = [-360, -270, -180, -90, -30, 0, 30].filter((t) => t >= lo);
  const days = useMemo(() => [...new Set(shown.map((e) => e.day))], [shown]);

  const pick = (ev: React.MouseEvent<SVGSVGElement>) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const vx = ((ev.clientX - r.left) / r.width) * W;
    let best: number | null = null, dist = 22;                   // snap within ~22 units (about 3% of the width)
    for (const d of days) { const dd = Math.abs(x(d) - vx); if (dd < dist) { dist = dd; best = d; } }
    setHot(best);
  };
  const at = hot === null ? [] : shown.filter((e) => e.day === hot || (hot <= lo + 4 && e.day <= lo + 4));
  const when = (d: number) => (d === 0 ? "On the call day" : d < 0 ? `${-d} day${d === -1 ? "" : "s"} before the call` : `${d} day${d === 1 ? "" : "s"} after the call`);
  const left = hot === null ? 0 : (x(hot) / W) * 100;
  const pays = at.filter((e) => e.kind === "patient_payment"), places = at.filter((e) => e.kind === "placement");

  return (
    <div className="dm-tl">
      <div className="dm-tlwrap">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="The patient's accounts and payments by day, the call at day 0"
          onMouseMove={pick} onMouseLeave={() => setHot(null)} onClick={pick}>
          <rect x={0} y={0} width={W} height={H} fill="transparent" />
          <rect x={x(0)} y={6} width={x(30) - x(0)} height={H - 30} className={revealed ? "dm-win on" : "dm-win"} />
          {!revealed && <text x={(x(0) + x(30)) / 2} y={54} textAnchor="middle" className="dm-q">?</text>}
          {[22, 52, 78].map((yy) => <line key={yy} x1={L} x2={W - R} y1={yy} y2={yy} className="dm-gl" />)}
          <line x1={x(0)} x2={x(0)} y1={6} y2={H - 24} className="dm-callline" />
          {ticks.map((t) => <text key={t} x={x(t)} y={H - 8} textAnchor="middle" className="dm-tick">{t === 0 ? "call" : t > 0 ? `+${t}` : t}</text>)}
          {hot !== null && <line x1={x(hot)} x2={x(hot)} y1={6} y2={H - 24} className="dm-guide" />}
          {shown.map((e, i) => {
            const on = hot !== null && at.includes(e);
            const cls = `dm-mk ${e.kind === "placement" ? "place" : e.kind}${on ? " hl" : hot !== null ? " dim" : ""}`;
            if (e.kind === "placement") return <path key={i} d={`M${x(e.day)} ${y.placement - 6}l6 11h-12z`} className={cls} />;
            const r = e.kind === "patient_payment" ? 4 + 6 * Math.sqrt(e.amount / maxPay) : 3.5;
            return <circle key={i} cx={x(e.day)} cy={y[e.kind]} r={r} className={cls} />;
          })}
        </svg>
        {hot !== null && at.length > 0 && (
          <div className="dm-tip" style={{ left: `${left}%`, transform: `translateX(${left < 18 ? "-8%" : left > 82 ? "-92%" : "-50%"})` }}>
            <div className="dm-tip-h">{hot <= lo + 4 && at.some((e) => e.day !== hot) ? "Older history (365+ days before)" : when(hot)}</div>
            {pays.length > 1 && <div className="dm-tip-row patient_payment"><span>{pays.length} patient payments</span><b>{money(pays.reduce((t, e) => t + e.amount, 0))}</b></div>}
            {places.length > 2 && <div className="dm-tip-row place"><span>{places.length} accounts placed</span><b>{money(places.reduce((t, e) => t + e.amount, 0))}</b></div>}
            {at.filter((e) => !(pays.length > 1 && e.kind === "patient_payment") && !(places.length > 2 && e.kind === "placement")).map((e, i) => (
              <div key={i} className={`dm-tip-row ${e.kind === "placement" ? "place" : e.kind}`}><span>{e.label}</span>{e.amount ? <b>{money(e.amount)}</b> : null}</div>
            ))}
          </div>
        )}
      </div>
      <div className="dm-legend"><span className="place">Account placed</span><span className="patient_payment">Patient payment (size = amount)</span>
        <span className="insurance_payment">Insurance or adjustment</span><span className="muted">point at the line for details{lo <= -365 ? " · older history at the left edge" : ""}</span></div>
    </div>
  );
}

function ScoreCard({ kind, s, before, title, q }: { kind: "pre" | "post"; s: DemoScore | null; before?: DemoScore | null; title: string; q: string }) {
  const [hover, setHoverNow] = useState(false);
  const leave = useRef<number | undefined>(undefined);
  // closing waits a moment, so the pointer can travel from the card to the breakdown in the middle of the screen
  const setHover = useCallback((on: boolean) => {
    window.clearTimeout(leave.current);
    if (on) setHoverNow(true); else leave.current = window.setTimeout(() => setHoverNow(false), 250);
  }, []);
  useEffect(() => () => window.clearTimeout(leave.current), []);
  const [pinned, setPinned] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => { setPinned(false); setHover(false); }, [s]);
  useEffect(() => {   // a pinned breakdown closes on a click anywhere else, or on Escape
    if (!pinned) return;
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setPinned(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setPinned(false); };
    document.addEventListener("mousedown", close);
    window.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", close); window.removeEventListener("keydown", esc); };
  }, [pinned]);
  if (!s) return <div className="dm-card dm-none"><div className="dm-kicker">{title}</div><p>Not scored.</p></div>;
  const open = hover || pinned;
  const top = [...(s.reasons_down ?? []).slice(0, 1), ...(s.reasons_up ?? []).slice(0, 1)];
  const delta = before ? s.probability - before.probability : null;
  return (
    <div ref={ref} className={`dm-card dm-score ${kind}${open ? " open" : ""}`} tabIndex={0} role="button" aria-expanded={open}
      aria-label={`${title}: ${pct(s.probability)} chance of paying. Show why.`}
      onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)} onFocus={() => setHover(true)} onBlur={() => setHover(false)}
      onClick={() => setPinned((p) => !p)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setPinned((p) => !p); } if (e.key === "Escape") setPinned(false); }}>
      <div className="dm-khead"><div className="dm-kicker">{title}</div>
        {delta !== null && (Math.round(delta * 100) === 0 ? <span className="dm-delta same">No change vs before</span>
          : <span className={delta > 0 ? "dm-delta up" : "dm-delta down"}>{delta > 0 ? "▲" : "▼"} {Math.abs(Math.round(delta * 100))} points vs before</span>)}</div>
      <p className="dm-q2">{q}</p>
      <div className="dm-big">
        <b>{pct(s.probability)}</b>
        <span>chance of paying</span>
      </div>
      <div className="dm-gauge"><span className={`t-${tierClass(s.tier)}`} style={{ width: `${Math.round(s.probability * 100)}%` }} /><i style={{ left: "50%" }} /></div>
      <div className="dm-meta">Score <b>{s.score}</b> · band <span className={`pp-tier t-${tierClass(s.tier)}`}>{s.tier}</span> {s.band_range}</div>
      <div className="dm-top">{top.map((r) => <span key={r.reason} className={r.points < 0 ? "pp-chip down" : "pp-chip up"}>{r.text} <b>{signed(Math.round(r.points))}</b></span>)}</div>
      <div className="dm-hint">{pinned ? "Pinned · click again to close" : "Hover or click for why"}</div>
      {open && <Breakdown s={s} title={title} pinned={pinned} onClose={() => { setPinned(false); setHoverNow(false); }} />}
    </div>
  );
}

/** Every input's points, biggest first: starting point + points = score. */
function Breakdown({ s, title, pinned, onClose }: { s: DemoScore; title: string; pinned: boolean; onClose: () => void }) {
  const rows = Object.entries(s.points).map(([k, v]) => ({ k, text: v.text, p: v.points })).sort((a, b) => Math.abs(b.p) - Math.abs(a.p));
  const big = rows.filter((r) => Math.abs(r.p) >= 0.5), small = rows.length - big.length;
  const max = Math.max(10, ...big.map((r) => Math.abs(r.p)));
  return (
    <div className="dm-pop" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={`Why: ${title}`}>
      <div className="dm-pop-h">Why {pct(s.probability)} {title.toLowerCase()}
        <button className="dm-pop-x" onClick={onClose} aria-label="Close">{pinned ? "Close ×" : "×"}</button></div>
      <div className="dm-row base"><span className="dm-name">Starting point</span><span className="dm-track" /><span className="dm-val">{Math.round(s.base)}</span></div>
      {big.map((r) => (
        <div className="dm-row" key={r.k}>
          <span className="dm-name">{r.k}{CALL_INPUTS.has(r.k) && <em className="dm-calltag">call</em>}<small>{r.text}</small></span>
          <span className="dm-track"><span className="dm-mid" />
            <span className={r.p < 0 ? "dm-fill neg" : "dm-fill pos"} style={r.p < 0 ? { right: "50%", width: `${(-r.p / max) * 50}%` } : { left: "50%", width: `${(r.p / max) * 50}%` }} /></span>
          <span className={r.p < 0 ? "dm-val neg" : "dm-val pos"}>{signed(Math.round(r.p))}</span>
        </div>
      ))}
      {small > 0 && <div className="dm-small">{small} more input{small === 1 ? "" : "s"} add less than one point</div>}
      <div className="dm-row total"><span className="dm-name">Score</span><span className="dm-track dm-eq">= {pct(s.probability)} chance · band {s.tier}</span><span className="dm-val">{s.score}</span></div>
      <p className="dm-pop-f">500 = even odds; every 20 points doubles the odds. Green adds, red takes away. Each input's points depend on that input alone.</p>
    </div>
  );
}

// the call-review dashboard: the site root on the website, /calls in the local app
const callLink = (id: string) => `${SITE ? "/" : `${import.meta.env.BASE_URL}calls`}?call=${encodeURIComponent(id)}`;

function CallCard({ cur }: { cur: Current }) {
  const c = cur.call;
  return (
    <section className="dm-card dm-call">
      <div className="dm-khead"><div className="dm-kicker">The call</div>
        {c.dashboard_id && <a className="dm-open" href={callLink(c.dashboard_id)} target="_blank" rel="noopener noreferrer"
          title="Opens the call in the call-review dashboard: transcript, sentiment on every turn, QA checklist and coaching">
          Open the call review ↗</a>}</div>
      <div className="dm-facts two">
        <Fact k="How it came about" v={c.channel_short} />
        <Fact k="Reached" v={c.reached ?? "—"} />
        <Fact k="Result" v={c.result ?? "No result recorded"} />
        <Fact k="Talk time" v={c.talk_seconds ? `${Math.max(1, Math.round(c.talk_seconds / 60))} min` : "—"} />
      </div>
      {c.actions.length > 0 && <div className="dm-actions">{c.actions.map((a) => <span key={a}>{a}</span>)}</div>}
      {(c.paid_on_call ?? 0) > 0 && <div className="dm-paidcall">Paid {money(c.paid_on_call ?? 0)} on the call</div>}
      {c.ai_summary && <blockquote className="dm-ai"><span>AI summary</span>{c.ai_summary}</blockquote>}
    </section>
  );
}

function Outcome({ cur, revealed, onReveal }: { cur: Current; revealed: boolean; onReveal: () => void }) {
  const o = cur.outcome;
  if (!revealed) return <div className="dm-reveal"><button onClick={onReveal}>Reveal what happened</button><span>Did the patient pay within 30 days?</span></div>;
  if (!o.known) return <div className="dm-result unknown"><b>Not known yet</b><span>The 30 days after this call run past the data Salud sent.</span></div>;
  const day = o.first_payment_after_day;
  return (
    <div className={o.paid ? "dm-result paid" : "dm-result notpaid"}>
      <b>{o.paid ? "✓ Paid" : "✗ Didn't pay within 30 days"}</b>
      <span>{o.paid ? `The first patient payment came ${day === 0 ? "on the call day" : `${day} day${day === 1 ? "" : "s"} after the call`}. ` : "No patient payment in the 30 days after the call. "}
        The model said {pct(cur.pre?.probability)} before the call{cur.post ? ` and ${pct(cur.post.probability)} after it` : ""}.</span>
    </div>
  );
}
