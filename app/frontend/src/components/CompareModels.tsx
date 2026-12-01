import { useState } from "react";
import type { ModelSummary, Target } from "../api/types";

const auc = (v: number | undefined) => (v === undefined ? "—" : v.toFixed(3));
const pct = (v: number | undefined) => (v === undefined ? "—" : `${Math.round(v * 100)}%`);
const LO = 0.6, HI = 0.95;                                   // the AUC axis of the dot chart
const x = (v: number) => `${((Math.min(Math.max(v, LO), HI) - LO) / (HI - LO)) * 100}%`;

/** Every model side by side on Salud's real calls (fair check) and on unseen simulated patients. */
export function CompareModels({ models }: { models: { pre: ModelSummary[]; post: ModelSummary[] } }) {
  const [target, setTarget] = useState<Target>("pre");
  const all = models[target];
  const rule = all.find((m) => m.model === "rule");
  const rows = all.filter((m) => m.model !== "rule").sort((a, b) => b.fair_real_auc - a.fair_real_auc);
  const best = rows[0];
  return (
    <div className="cm">
      <div className="pp-controls pp-sub">
        <div className="pp-seg" role="tablist" aria-label="Model">
          <button role="tab" aria-selected={target === "pre"} className={target === "pre" ? "on" : ""} onClick={() => setTarget("pre")}>Before the call</button>
          <button role="tab" aria-selected={target === "post"} className={target === "post" ? "on" : ""} onClick={() => setTarget("post")}>After the call</button>
        </div>
      </div>
      <p className="pp-q">The final model and the five models the team built, scored on the same {rows[0]?.calls_with_outcome ?? ""} real calls with a known
        outcome, and on {target === "pre" ? "1,702" : "1,365"} simulated patients none of them saw. AUC is the chance a payer is scored above a non-payer
        (0.5 = coin toss).</p>

      <section className="card pp-panel">
        <div className="card-head">How each model ranks payers</div>
        <p className="reason">● Salud's real calls (fair check: no call scored by a model trained on it) · ◆ unseen simulated patients ·
          the dashed line is the rule "paid before, most recent first" on the real calls.</p>
        <div className="cm-chart">
          <div className="cm-axis"><span style={{ left: x(0.6) }}>0.60</span><span style={{ left: x(0.7) }}>0.70</span>
            <span style={{ left: x(0.8) }}>0.80</span><span style={{ left: x(0.9) }}>0.90</span></div>
          {[...rows, ...(rule ? [rule] : [])].map((m) => (
            <div key={m.model} className={m.model === "final" ? "cm-row final" : m.model === "rule" ? "cm-row rule" : "cm-row"}>
              <div className="cm-name">{m.name}{m.owner && m.model !== "final" ? <em> · {m.owner}</em> : null}</div>
              <div className="cm-track">
                {rule && <span className="cm-rule" style={{ left: x(rule.fair_real_auc) }} />}
                {m.fair_real_auc_fold_sd !== undefined && (
                  <span className="cm-sd" style={{ left: x(m.fair_real_auc - m.fair_real_auc_fold_sd), width: `calc(${x(m.fair_real_auc + m.fair_real_auc_fold_sd)} - ${x(m.fair_real_auc - m.fair_real_auc_fold_sd)})` }} />)}
                <span className="cm-dot real" style={{ left: x(m.fair_real_auc) }} title={`Real calls (fair): ${auc(m.fair_real_auc)}`} />
                <span className="cm-dot syn" style={{ left: x(m.synthetic_test_auc) }} title={`Unseen simulated patients: ${auc(m.synthetic_test_auc)}`} />
              </div>
              <div className="cm-vals"><b>{auc(m.fair_real_auc)}</b> <span>· {auc(m.synthetic_test_auc)}</span></div>
            </div>
          ))}
        </div>
        <p className="reason">The grey band is ± one fold standard deviation of the real check: with so few real calls, models whose bands overlap
          can't be told apart.</p>
      </section>

      <div className="pp-tablewrap">
        <table className="table cm-table">
          <thead><tr><th>Model</th><th className="r">Real calls, fair check</th><th className="r">Unseen simulated patients</th>
            <th className="r">Top third paid</th><th className="r">Bottom third paid</th><th className="r">Predicted vs paid</th><th>Explains each score</th></tr></thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.model} className={m.model === "final" ? "cm-final" : ""}>
                <td><b>{m.name}</b>{m.owner && m.model !== "final" ? <span className="cm-owner"> · {m.owner}</span> : null}
                  <div className="cm-desc">{m.description}</div>
                  {m.trained_with_real_calls && <span className="cm-flag" title="Its scores below include calls it was trained on">trained with these real calls</span>}</td>
                <td className="r">{auc(m.fair_real_auc)}{m.fair_real_auc_fold_sd !== undefined && <div className="cm-desc">± {m.fair_real_auc_fold_sd.toFixed(2)}</div>}</td>
                <td className="r">{auc(m.synthetic_test_auc)}{m.synthetic_test_ci && <div className="cm-desc">{auc(m.synthetic_test_ci[0])}–{auc(m.synthetic_test_ci[1])}</div>}</td>
                <td className="r">{pct(m.top_third_pay_rate)}{m.trained_with_real_calls && <sup>*</sup>}</td>
                <td className="r">{pct(m.bottom_third_pay_rate)}{m.trained_with_real_calls && <sup>*</sup>}</td>
                <td className="r">{pct(m.mean_probability)} vs {pct(m.pay_rate)}</td>
                <td>{m.explains_scores ? <span className="pp-out paid">✓ points and reasons</span> : <span className="pp-out unknown">probability only</span>}</td>
              </tr>
            ))}
            {rule && (
              <tr className="cm-rulerow"><td><b>{rule.name}</b><div className="cm-desc">no model: the benchmark</div></td>
                <td className="r">{auc(rule.fair_real_auc)}</td><td className="r">{auc(rule.synthetic_test_auc)}</td>
                <td className="r" colSpan={3}></td><td><span className="pp-out unknown">an order only</span></td></tr>)}
          </tbody>
        </table>
      </div>
      <ul className="cm-notes">
        {rule && (() => {
          const gaps = rows.map((m) => m.fair_real_auc - rule.fair_real_auc);
          const below = rows.filter((m) => m.fair_real_auc < rule.fair_real_auc);
          return <li><b>On the real calls, {below.length === 0 ? "every model beats the rule" : `${rows.length - below.length} of ${rows.length} models beat the rule`}
            {" "}by {auc(Math.min(...gaps.filter((g) => g >= 0)))}–{auc(Math.max(...gaps))}</b>{below.length > 0 ? ` (${below.map((m) => m.name).join(", ")} doesn't)` : ""},
            and the models are within each other's uncertainty{best ? ` (highest: ${best.name}, ${auc(best.fair_real_auc)})` : ""}. With so few real
            calls, the simulated patients separate them more reliably.</li>;
        })()}
        <li><b>The final model is the one to use:</b> it is as accurate as the best, and it is the only one that explains every score
          with exact points and reasons.</li>
        <li><sup>*</sup> Models marked "trained with these real calls" saw these calls in training, so their pay rates by third look better than
          they are; their fair check (first column) is the one to compare.</li>
      </ul>
    </div>
  );
}
