import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { PropensityCall, Reason, Target, TargetMetrics } from "../api/types";
import { useApi } from "../api/useApi";
import { AppHeader } from "../components/AppHeader";
import { CompareModels } from "../components/CompareModels";
import { PatientStory } from "../components/PatientStory";

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
const auc = (v: number) => v.toFixed(2);
const signed = (v: number) => (v > 0 ? `+${v}` : `${v}`.replace("-", "−"));
const TIER_LABEL: Record<string, string> = { "A+": "80%+", A: "65–80%", B: "50–65%", C: "35–50%", D: "20–35%", E: "under 20%" };
const fmtDate = (s: string | null) =>
  s ? new Date(s).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "—";
const channelShort = (c: string | null) =>
  !c ? "—" : c.startsWith("Inbound") ? "Called in" : c.includes("Campaign") ? "Campaign call" : c.includes("Manual") ? "Manual call" : "No connection";

export function Phase2() {
  const s = useApi(api.propensityScores, []);
  const [target, setTarget] = useState<Target>("pre");
  const [present, setPresent] = useState(true);
  const [open, setOpen] = useState<string | null>(null);
  const [view, setView] = useState<"story" | "list" | "compare">("story");
  // one name per call, the same in both views: "Call N" by the before-call score (highest first)
  const labels = useMemo(() => new Map((s.data?.calls ?? []).filter((c) => c.target === "pre" && c.scored)
    .sort((a, b) => (b.probability ?? 0) - (a.probability ?? 0)).map((c, i) => [c.call_id, `Call ${i + 1}`])), [s.data]);

  const calls = useMemo(() => (s.data?.calls ?? []).filter((c) => c.target === target), [s.data, target]);
  const scored = calls.filter((c) => c.scored);
  const notScored = calls.filter((c) => !c.scored);
  const m: TargetMetrics | undefined = s.data?.available ? s.data.run.metrics[target] : undefined;

  return (
    <div className="page-shell">
      <AppHeader title="Payment Propensity" sub="Who is likely to pay within 30 days · Salud's real calls" />
      <main className="page">
        <h2 className="title">Who is likely to pay?</h2>
        <p className="lead">The final model's score for each of Salud's real calls, why it is high or low, and whether the patient paid.</p>
        {s.loading && <p className="lead"><span className="spin" />Loading…</p>}
        {s.error && <p className="error">Couldn't load: {s.error}</p>}
        {s.data && !s.data.available && <p className="lead">{s.data.reason}</p>}
        {s.data?.available && m && (
          <>
            <div className="pp-controls">
              <div className="pp-seg" role="tablist" aria-label="View">
                <button role="tab" aria-selected={view === "story"} className={view === "story" ? "on" : ""} onClick={() => setView("story")}>Patient story</button>
                <button role="tab" aria-selected={view === "list"} className={view === "list" ? "on" : ""} onClick={() => setView("list")}>All calls</button>
                {s.data.run?.metrics.models && <button role="tab" aria-selected={view === "compare"} className={view === "compare" ? "on" : ""} onClick={() => setView("compare")}>Compare models</button>}
              </div>
              <label className="pp-toggle"><input type="checkbox" checked={present} onChange={(e) => setPresent(e.target.checked)} /> Presentation mode (hide call dates and IDs)</label>
            </div>
            {view === "story" && (
              <>
                <p className="pp-q">One of Salud's real patients, step by step: their accounts and payments, the score before the call, what happened on the
                  call, how that changed the score, and whether they paid.</p>
                <PatientStory calls={s.data.calls} label={labels} present={present} />
              </>
            )}
            {view === "compare" && s.data.run?.metrics.models && <CompareModels models={s.data.run.metrics.models} />}
            {view === "list" && (<>
            <div className="pp-controls pp-sub">
              <div className="pp-seg" role="tablist" aria-label="Model">
                <button role="tab" aria-selected={target === "pre"} className={target === "pre" ? "on" : ""} onClick={() => { setTarget("pre"); setOpen(null); }}>Before the call</button>
                <button role="tab" aria-selected={target === "post"} className={target === "post" ? "on" : ""} onClick={() => { setTarget("post"); setOpen(null); }}>After the call</button>
              </div>
            </div>
            <p className="pp-q">{target === "pre"
              ? "Before calling: will this patient make a payment from the call day to 30 days after?"
              : "After a call with no payment on it: will the patient pay in the 30 days after?"}</p>

            <div className="kpis pp-kpis">
              <div className="kpi"><div className="k">Ranks payers above non-payers</div>
                <div className="v">{auc(m.model_auc.auc)} <span className="pp-vs">vs rule {auc(m.rule_auc.auc)}</span></div>
                <div className="s">AUC; 95% interval {auc(m.model_auc.low)}–{auc(m.model_auc.high)} (rule {auc(m.rule_auc.low)}–{auc(m.rule_auc.high)})</div></div>
              <div className="kpi"><div className="k">Top third of scores paid</div>
                <div className="v">{pct(m.by_third[0].model_pay_rate)} <span className="pp-vs">vs bottom {pct(m.by_third[2].model_pay_rate)}</span></div>
                <div className="s">rule: top {pct(m.by_third[0].rule_pay_rate)}, bottom {pct(m.by_third[2].rule_pay_rate)}</div></div>
              <div className="kpi"><div className="k">Predicted vs paid</div>
                <div className="v">{pct(m.mean_probability)} <span className="pp-vs">vs {pct(m.pay_rate)}</span></div>
                <div className="s">average over {m.with_outcome} calls with a known outcome</div></div>
              <div className="kpi"><div className="k">Calls scored</div>
                <div className="v">{m.scored} <span className="pp-vs">of {m.scored + m.not_scored}</span></div>
                <div className="s">{m.not_scored} can't be scored (listed at the end)</div></div>
            </div>

            <div className="pp-grid">
              <section className="card pp-panel">
                <div className="card-head">Pay rate by third of the score</div>
                <p className="reason">Real calls with a known outcome, split into thirds by the model's score and by the rule's order.</p>
                {m.by_third.map((g) => (
                  <div className="pp-third" key={g.group}>
                    <div className="pp-third-name">{g.group}</div>
                    <Bar label="Model" value={g.model_pay_rate} strong />
                    <Bar label="Rule" value={g.rule_pay_rate} />
                  </div>
                ))}
              </section>
              <section className="card pp-panel">
                <div className="card-head">Are the probabilities right?</div>
                <p className="reason">Calls grouped by score band: what the model predicted against what happened.</p>
                <table className="table pp-small">
                  <thead><tr><th>Band</th><th className="r">Calls</th><th className="r">Predicted</th><th className="r">Paid</th></tr></thead>
                  <tbody>{m.by_tier.map((t) => (
                    <tr key={t.tier}><td><span className={`pp-tier t-${tierClass(t.tier)}`}>{t.tier}</span> {TIER_LABEL[t.tier]}</td>
                      <td className="r">{t.calls}</td><td className="r">{pct(t.mean_probability)}</td><td className="r">{pct(t.pay_rate)}</td></tr>
                  ))}</tbody>
                </table>
                {m.by_tier.filter((t) => t.calls >= 5 && Math.abs(t.mean_probability - t.pay_rate) > 0.15).map((t) => (
                  <p className="notes pp-gap" key={t.tier}>Band {t.tier}: predicted {pct(t.mean_probability)} but {pct(t.pay_rate)} paid
                    ({t.calls} calls). {t.mean_probability > t.pay_rate ? "The model is over-confident here" : "The model is too cautious here"}
                    {target === "post" ? ", likely because the payment-plan and promise points come from the simulation and aren't confirmed on real calls." : "."}</p>
                ))}
              </section>
            </div>

            <h3 className="section-h">Real calls, highest score first · click a call for its reasons</h3>
            <div className="pp-tablewrap">
              <table className="table pp-calls">
                <thead><tr><th>#</th><th>Call</th><th>How the call happened</th><th>Payment history</th><th>Chance of paying</th>
                  <th>Main reasons</th><th>Outcome</th></tr></thead>
                <tbody>
                  {scored.map((c, i) => (
                    <CallRow key={c.call_id} c={c} rank={i + 1} name={labels.get(c.call_id) ?? `Call ${i + 1}`} present={present} open={open === c.call_id}
                      onToggle={() => setOpen(open === c.call_id ? null : c.call_id)} />
                  ))}
                </tbody>
              </table>
            </div>

            {notScored.length > 0 && (
              <details className="pp-notscored">
                <summary>{notScored.length} calls not scored</summary>
                <table className="table pp-small">
                  <thead><tr><th>Call</th><th>How the call happened</th><th>Why not scored</th><th>Outcome</th></tr></thead>
                  <tbody>{notScored.map((c, i) => (
                    <tr key={c.call_id}><td>{present ? `Unscored ${i + 1}` : fmtDate(c.call_at)}</td><td>{channelShort(c.channel)}</td>
                      <td>{c.not_scored_reason}</td><td><Outcome c={c} /></td></tr>
                  ))}</tbody>
                </table>
              </details>
            )}

            </>)}

            <details className="pp-about">
              <summary>How these scores are made</summary>
              <ul>
                <li>The model is a monotone additive model (LightGBM, one input per tree), trained only on simulated calls tuned to
                  Salud's data, so no real call here was scored by a model that saw it.</li>
                <li>Score = 500 + points from each input; 20 points double the odds of paying. Each input's points are exact, so the
                  reasons always add up to the score, and more recent or frequent payments, a promise or a plan never lower it.</li>
                <li>The "rule" is "patients who paid before first, most recent payers first", with no model.</li>
                <li>On unseen simulated patients this model scores {auc(m.synthetic_test_auc)} ({auc(m.synthetic_test_ci[0])}–{auc(m.synthetic_test_ci[1])});
                  the notebook's fair real-call check gives {auc(m.fair_real_auc_notebook)}.</li>
                <li>With {m.with_outcome} real calls, every number here is uncertain (see the intervals).
                  {target === "post" ? " After the call, the payment-plan and promise points come from the simulation and aren't yet confirmed on real calls." : ""}</li>
                <li>Scoring run {s.data.run.run_id}. Real data: this page runs only on your machine.</li>
              </ul>
            </details>
          </>
        )}
      </main>
    </div>
  );
}

function tierClass(t: string | null) { return (t ?? "").replace("+", "p"); }

function Bar({ label, value, strong }: { label: string; value: number; strong?: boolean }) {
  return (
    <div className="pp-bar">
      <span className="pp-bar-label">{label}</span>
      <span className="pp-bar-track"><span className={strong ? "pp-bar-fill strong" : "pp-bar-fill"} style={{ width: `${Math.round(value * 100)}%` }} /></span>
      <span className="pp-bar-val">{pct(value)}</span>
    </div>
  );
}

function Outcome({ c }: { c: PropensityCall }) {
  if (c.paid === null) return <span className="pp-out unknown">Not known yet</span>;
  return c.paid ? <span className="pp-out paid">✓ Paid</span> : <span className="pp-out notpaid">✗ Didn't pay</span>;
}

function Chips({ items, kind }: { items: Reason[] | null; kind: "up" | "down" }) {
  if (!items?.length) return null;
  return <>{items.slice(0, 2).map((r) => <span key={r.reason} className={`pp-chip ${kind}`}>{r.text} <b>{signed(r.points)}</b></span>)}</>;
}

function CallRow({ c, rank, name, present, open, onToggle }: { c: PropensityCall; rank: number; name: string; present: boolean; open: boolean; onToggle: () => void }) {
  return (
    <>
      <tr className={open ? "pp-row open" : "pp-row"} onClick={onToggle} tabIndex={0} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onToggle()} aria-expanded={open}>
        <td className="pp-rank">{rank}</td>
        <td>{present ? name : <>{fmtDate(c.call_at)}<div className="pp-id">{c.tcn_record_id}</div></>}</td>
        <td>{channelShort(c.channel)}</td>
        <td>{c.history}</td>
        <td className="pp-score">
          <span className={`pp-tier t-${tierClass(c.tier)}`}>{c.tier}</span>
          <span className="pp-meter"><span style={{ width: `${Math.round((c.probability ?? 0) * 100)}%` }} /></span>
          <b>{pct(c.probability)}</b>
        </td>
        <td><div className="pp-reasons"><Chips items={c.reasons_down} kind="down" /><Chips items={c.reasons_up} kind="up" /></div></td>
        <td><Outcome c={c} /></td>
      </tr>
      {open && (
        <tr className="pp-detail"><td colSpan={7}><Detail c={c} /></td></tr>
      )}
    </>
  );
}

function Detail({ c }: { c: PropensityCall }) {
  const pts = Object.entries(c.points ?? {}).map(([k, x]) => [k, x.points, x.text] as const)
    .filter(([, v]) => Math.abs(v) >= 0.5).sort((a, b) => a[1] - b[1]);
  const max = Math.max(10, ...pts.map(([, v]) => Math.abs(v)));
  return (
    <div className="pp-detail-body">
      <div className="pp-detail-head">
        <div><div className="k">Score</div><div className="v">{c.score}</div></div>
        <div><div className="k">Chance of paying</div><div className="v">{pct(c.probability)}</div></div>
        <div><div className="k">Band</div><div className="v">{c.tier} <span className="pp-vs">{TIER_LABEL[c.tier ?? ""]}</span></div></div>
        <div><div className="k">Outcome</div><div className="v"><Outcome c={c} /></div></div>
      </div>
      <p className="reason">Points each reason adds to the score (500 = even odds; 20 points double the odds).</p>
      <div className="pp-points">
        {pts.map(([k, v, text]) => (
          <div className="pp-pt" key={k}>
            <span className="pp-pt-name">{k}<em> · {text}</em></span>
            <span className="pp-pt-track">
              <span className="pp-pt-mid" />
              <span className={v < 0 ? "pp-pt-bar neg" : "pp-pt-bar pos"}
                style={v < 0 ? { right: "50%", width: `${(Math.abs(v) / max) * 50}%` } : { left: "50%", width: `${(v / max) * 50}%` }} />
            </span>
            <span className={v < 0 ? "pp-pt-val neg" : "pp-pt-val pos"}>{signed(Math.round(v))}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
