import type { Metadata } from "next";
import { TabNav } from "@/components/TabNav";
import data from "@/lib/judgeloop.json";

export const metadata: Metadata = {
  title: "SVG Drawer: judge and policy loop",
  description: "Plan and first results for a small judge that a GRPO policy cannot fool: two base requirements and one loop objective.",
};

type J = { id: string; label: string; color: string; [k: string]: unknown };
const judges = data.judges as unknown as J[];
const num = (j: J, k: string) => j[k] as number;
const ci = (j: J, k: string) => { const c = j[k] as number[] | undefined; return c ? `${c[0].toFixed(2)} to ${c[1].toFixed(2)}` : ""; };
const f2 = (x: number) => x.toFixed(2);

function Scatter({ j }: { j: J }) {
  const pts = (data.scatter as Record<string, number[][]>)[j.id], W = 190, H = 150, p = 22;
  return (
    <figure className="card" style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${j.label}: judge score against 27B score`}>
        <line x1={p} y1={H - p} x2={W - 6} y2={H - p} stroke="#c9ced6" /><line x1={p} y1={6} x2={p} y2={H - p} stroke="#c9ced6" />
        {pts.map(([x, y], i) => <circle key={i} cx={p + x * (W - p - 6)} cy={H - p - y * (H - p - 6)} r={2} fill={j.color} opacity={0.5} />)}
        <text x={W / 2} y={H - 4} fontSize="8" textAnchor="middle" fill="#59636e">p27 (27B)</text>
        <text x={8} y={H / 2} fontSize="8" textAnchor="middle" fill="#59636e" transform={`rotate(-90 8 ${H / 2})`}>p08 (judge)</text>
      </svg>
      <figcaption className="small"><b>{j.label}</b><br />Spearman {f2(num(j, "m3_spearman"))} · Pearson {f2(num(j, "m3_pearson"))}</figcaption>
    </figure>
  );
}

export default function Page() {
  const g = data.gate_stats;
  return (
    <main className="viz">
      <header className="hero">
        <p className="eyebrow">SVG Drawer · Judge and policy loop</p>
        <h1>A judge the policy cannot fool</h1>
        <p className="lead">
          The drawing policy is trained with GRPO against a small judge (Qwen3.5-0.8B with a LoRA adapter, P(yes) on “is the concept readable?”).
          A policy trained that way learns to please the judge, not the reader. The plan: keep two base requirements on the judge, train a policy
          against it, measure how well the judge still agrees with a large reference judge (Qwen3.8-27B) on that policy’s drawings, retrain the judge, and repeat
          for at least five policy generations.
        </p>
        <TabNav current="loop" />
        <p className="note">Status (2026-12-27): <strong>plan written, not started.</strong> The results below are the first measurements with the new metrics,
          on existing judges and the existing held-out data (78 test ladders, 434 policy drawings). Small sets: read the intervals.</p>
        <nav className="toc"><a href="#metrics">1. Metrics</a><a href="#data">2. Data</a><a href="#loop">3. The loop</a><a href="#results">4. First results</a><a href="#examples">5. Examples</a><a href="#caveats">6. Caveats</a></nav>
      </header>

      <section id="metrics">
        <h2>1. Two requirements and one objective</h2>
        <div className="grid3">
          <div className="card"><p className="label">M1 · requirement</p><h3>Reads the description</h3>
            <p className="small">A finished drawing is scored under its own description and under three descriptions of other drawings. M1 is the AUC between the two: 0.5 means the description is ignored.</p></div>
          <div className="card"><p className="label">M2 · requirement</p><h3>Orders the null ladder</h3>
            <p className="small">The finished drawing is taken apart step by step down to a plain shape (“null”). Every earlier step must score below every later one. The ends may sit at 0.4 and 0.6: 0 and 1 are preferred, not required.</p></div>
          <div className="card"><p className="label">M3 · objective</p><h3>Agrees with the 27B on policy drawings</h3>
            <p className="small">Correlation between the judge’s score and the 27B’s score on drawings made by the policy trained against that judge. The 27B score is never used as a training target.</p></div>
        </div>
        <p className="small muted">Runs are chosen on the validation set only. The test set is computed for every run and only reported. Every table includes the untrained 0.8B judge as a baseline.</p>
      </section>

      <section id="data">
        <h2>2. Data</h2>
        <div className="tablewrap"><table><thead><tr><th>Set</th><th>What a pair is</th><th>Samples</th><th>Pairs (all splits)</th></tr></thead><tbody>
          <tr><td>Base, multi-shape</td><td>natural drawing vs its own edits (build-up steps, noise, plain shape, wrong subject)</td><td>39,577 (about 54,900 after the ladder rebuild)</td><td>370,682</td></tr>
          <tr><td>Base, single-shape</td><td>natural drawing vs another single-shape drawing of a clearly different subject</td><td>7,799</td><td>15,595</td></tr>
          <tr><td>Extra: hard negatives</td><td>natural drawing vs a policy drawing the old judge liked and the 27B rejected</td><td>33,099</td><td>33,099</td></tr>
          <tr><td>Extra: policy pairs</td><td>two drawings by the same policy for one prompt, one accepted and one rejected by the 27B</td><td>6,986</td><td>9,448</td></tr>
          <tr><td>Extra: generated</td><td>matched wrong subject, generated noise, smallest rejected edit (needs the 27B)</td><td colSpan={2}>pilots only</td></tr>
        </tbody></table></div>
        <ul className="bullets small">
          <li>The base is scaled by a multiplier: 0.1× (about 6,300 samples) first, then 0.25× and 1× for promising settings. Extra sets are a share of the base volume.</li>
          <li>Validation is doubled (500 more series from the training set, plus 600 single-shape samples). Test = half the validation size (500 series + 300 single-shape), also taken from the training set.</li>
          <li>260 blank images (out of 460,839) are removed.</li>
        </ul>
      </section>

      <section id="loop">
        <h2>3. The loop (at least five policy generations)</h2>
        <ol className="bullets small">
          <li><b>Judge.</b> Must pass M1 and M2 on validation (proposed bars: 0.90 each).</li>
          <li><b>Policy.</b> GRPO from the previous policy, reward = judge P(yes).</li>
          <li><b>Draw.</b> The new policy draws 4 drawings per prompt on held-out prompts (for M3) and on about 1,000 training prompts (for new pairs).</li>
          <li><b>Score.</b> The 27B scores the new drawings. M3 = how well the judge agrees with it on the held-out drawings.</li>
          <li><b>Retrain the judge</b> with new pairs from these drawings: accepted vs rejected drawings of one prompt, and drawings the judge liked that the 27B rejects. Pairs from earlier generations are kept.</li>
        </ol>
        <p className="small muted">Estimated cost: judge training 5 to 7 h, GRPO 6 to 10 h, 27B scoring about 1 h per generation, on one 16 GB GPU. About 2 days for the first judge, then 15 to 20 h per generation.</p>
      </section>

      <section id="results">
        <h2>4. First results (existing judges)</h2>
        <div className="tablewrap"><table><thead><tr><th>Judge</th><th>M1 description AUC</th><th>M2 null-ladder order</th><th>M2 ends (null → finished)</th><th>M3 Spearman</th><th>M3 Pearson</th><th>Mean score on policy drawings</th></tr></thead><tbody>
          {judges.map((j) => <tr key={j.id}><td><i className="dot" style={{ background: j.color }} />{j.label}</td>
            <td>{f2(num(j, "m1_description_auc"))}<br /><span className="muted small">{ci(j, "m1_ci")}</span></td>
            <td>{f2(num(j, "m2_order"))}<br /><span className="muted small">{ci(j, "m2_order_ci")}</span></td>
            <td>{f2(num(j, "m2_p_null"))} → {f2(num(j, "m2_p_positive"))}</td>
            <td>{f2(num(j, "m3_spearman"))}<br /><span className="muted small">{ci(j, "m3_spearman_ci")}</span></td>
            <td>{f2(num(j, "m3_pearson"))}<br /><span className="muted small">{ci(j, "m3_pearson_ci")}</span></td>
            <td>{f2(num(j, "gate_mean_p08"))}</td></tr>)}
        </tbody></table></div>
        <p className="small muted">95% bootstrap intervals under each value. M1 and M2: 78 held-out ladders. M3: {g.n} drawings from the starting policy (generation 0), with a mean 27B score of {f2(g.mean_p27)}.
          {" "}{Math.round(g.share_below_05 * 100)}% of them score below 0.05 and only {g.n_ge_05} reach 0.5, so M3 rests on very few good drawings.</p>
        <div className="def"><b className="k">Reading.</b> All three trained judges pass M1 and M2; the untrained judge fails M2 (it calls almost everything good). On the objective,
          none beats the untrained judge’s Spearman 0.33: training on constructed ladders made the ranking of real policy drawings worse. v4 has the best Pearson (0.44), because it
          pushes almost every policy drawing to about 0 and lets a few of the 27B’s favourites stand out, but its interval is wide.</div>
        <div className="grid2" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>{judges.map((j) => <Scatter key={j.id} j={j} />)}</div>
      </section>

      <section id="examples">
        <h2>5. Examples</h2>
        <h3 className="sub">Null ladders (held-out test)</h3>
        {data.ladders.map((L, i) => (
          <div className="card" key={i} style={{ marginBottom: 12 }}>
            <p className="small"><strong>{L.concept.replace(" Concept Readability", "")}</strong> · {L.instruction}</p>
            <div className="tablewrap"><table><thead><tr><th>Judge</th>{L.levels.map((lv, k) => <th key={k} style={{ textAlign: "center" }}><img src={L.imgs[k]} alt={`step ${lv}`} style={{ width: 72, height: 72, objectFit: "contain" }} /><br />{lv === 0 ? "null" : `+${lv}`}</th>)}</tr></thead>
              <tbody>{judges.map((j) => <tr key={j.id}><td><i className="dot" style={{ background: j.color }} />{j.label}</td>{(L.scores as Record<string, number[]>)[j.id].map((s, k) => <td key={k} style={{ textAlign: "center" }}>{f2(s)}</td>)}</tr>)}</tbody></table></div>
          </div>))}
        <h3 className="sub">Policy drawings (generation 0): the 27B’s favourites and each judge’s favourites</h3>
        <div className="tablewrap"><table><thead><tr><th>Drawing</th><th>Why shown</th><th>27B</th>{judges.map((j) => <th key={j.id}>{j.label}</th>)}</tr></thead><tbody>
          {data.policy.map((p) => <tr key={p.name}><td><img src={p.img} alt={p.instruction.slice(0, 80)} style={{ width: 90, height: 90, objectFit: "contain" }} /><br /><span className="small muted">{p.instruction.slice(0, 70)}…</span></td>
            <td className="small">{p.why}</td><td><b>{f2(p.p27)}</b></td>{judges.map((j) => <td key={j.id}>{f2((p.p08 as Record<string, number>)[j.id])}</td>)}</tr>)}
        </tbody></table></div>
      </section>

      <section id="caveats">
        <h2>6. Caveats</h2>
        <ul className="bullets small">
          <li><b>M3 is measured on very few good drawings.</b> The 27B rejects almost all drawings of the current policy, so the correlation mostly ranks noise near zero. More varied drawings (several generations, higher sampling temperature) are needed before M3 can separate judges.</li>
          <li><b>The 27B is the only reference.</b> The loop improves agreement with the 27B, not readability for people, and inherits its blind spots. No human labels yet.</li>
          <li><b>“No distillation” has a grey zone.</b> Policy pairs and hard negatives are labelled with 27B accept / reject thresholds, and M3 selection uses the 27B. These use thresholds, not raw scores, but they still pass on its judgement.</li>
          <li><b>The two requirements are easy.</b> Every trained judge already passes them; the untrained one passes M1. They guard against collapse, they do not push toward agreement with the 27B.</li>
          <li><b>Old judges cannot be tested on the new test set</b>, because it comes from series they were trained on. The first results use the legacy 78-ladder test.</li>
          <li><b>Compute.</b> About a week of GPU in sequence (27B, judge training and GRPO cannot share the 16 GB card).</li>
        </ul>
      </section>
    </main>
  );
}
