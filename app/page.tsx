import { TabNav } from "@/components/TabNav";
import story from "@/lib/story.json";

type M = Record<string, number | number[]>;
const S = story as unknown as {
  labels: Record<string, string>; colors: Record<string, string>; judges: string[]; metrics: Record<string, M>; n_prompts: number;
  all_judges: { id: string; group: string; passes: boolean; m3a_within_prompt: number; m3a_ci: number[]; m1_description_auc: number; m2_order: number }[];
  ladders: { concept: string; instruction: string; levels: number[]; imgs: string[]; scores: Record<string, number[]> }[];
  caveat: { n: number; mean_p27: number; n_hi: number; hi_rejected: number; mean_p08: Record<string, number>; favourites: { img: string; instruction: string; p08: number; p27: number }[] };
  grid: { instruction: string; drawings: { name: string; img: string; p27: number; p08: Record<string, number> }[]; pick: Record<string, string> }[];
  mean_pick: Record<string, number>; hit_rate: Record<string, number>; ties: Record<string, { pairs: number; near_ties: number }>;
};
const f2 = (x: number) => x.toFixed(2);
const pct = (x: number) => `${Math.round(100 * x)}%`;
const m = (j: string, k: string) => S.metrics[j][k] as number;
const ci = (j: string, k: string) => { const c = S.metrics[j][k] as number[] | undefined; return c ? `${f2(c[0])} to ${f2(c[1])}` : ""; };
const NAME: Record<string, string> = { untrained: "untrained 0.8B", v3_10k: "ladder judge (v3_10k)", v4: "+ hard negatives (v4)", big_v6: "6× data (big_v6)", listwise_v3: "ladder judge, small (3 epochs)", listwise_v2: "ladder v2", listwise: "ladder v1", listwise_1k: "ladder v1 (1k)" };
const GC: Record<string, string> = { main: "#4c6ef5", "loss grid (500 series, 2 epochs)": "#adb5bd", "earlier ladder runs": "#2f9e44" };

function Flow() {
  const steps = [
    ["Prompt", "“A tall wooden dresser with three drawers…”"],
    ["Policy (0.8B) draws 8 SVGs", "Qwen3.5-0.8B writes SVG code, sampled 8 times for the same prompt."],
    ["Render", "Each SVG becomes a 1000 px image. Invalid or blank SVG = reward 0."],
    ["Custom judge (0.8B) scores", "“Is the concept readable?” → P(yes), read from the yes / no logits."],
    ["Group-relative advantage", "Each drawing is compared with the 7 others of its group: advantage = (score − group mean) / group spread."],
    ["Policy update", "Drawings above their group’s mean become more likely, those below less likely."],
  ];
  return <ol className="flow">{steps.map(([t, d], i) => <li key={i}><span className="num">{i + 1}</span><div><h3>{t}</h3><p>{d}</p></div></li>)}</ol>;
}

function Ladder() {
  const L = S.ladders[0];
  return (
    <div className="card">
      <p className="small"><strong>{L.concept.replace(" Concept Readability", "")}</strong> · {L.instruction}</p>
      <div className="tablewrap"><table><thead><tr><th>Step</th>{L.levels.map((lv, k) => <th key={k} style={{ textAlign: "center" }}><img src={L.imgs[k]} alt={`ladder step ${lv}`} style={{ width: 76, height: 76, objectFit: "contain" }} /><br />{lv === 0 ? "plain shape" : lv === L.levels[L.levels.length - 1] ? "finished" : `part ${lv}`}</th>)}</tr></thead>
        <tbody>{["untrained", "v3_10k"].map((j) => <tr key={j}><td><i className="dot" style={{ background: S.colors[j] }} />{NAME[j]}</td>{L.scores[j].map((s, k) => <td key={k} style={{ textAlign: "center" }}>{f2(s)}</td>)}</tr>)}</tbody></table></div>
      <p className="small muted">A real drawing taken apart step by step. The trained judge learns to score each step above the previous one; the untrained model calls almost everything readable.</p>
    </div>
  );
}

function AllJudges() {
  const R = S.all_judges, W = 760, row = 18, x0 = 230, x1 = W - 140, sx = (v: number) => x0 + ((v - 0.3) / 0.7) * (x1 - x0);
  return (
    <div className="card" style={{ overflowX: "auto" }}>
      <svg viewBox={`0 0 ${W} ${R.length * row + 30}`} width="100%" role="img" aria-label="M3a of every judge with its 95% interval">
        {[0.3, 0.5, 0.7, 0.9].map((t) => <g key={t}><line x1={sx(t)} x2={sx(t)} y1={4} y2={R.length * row + 6} stroke={t === 0.5 ? "#868e96" : "#e9ecef"} strokeDasharray={t === 0.5 ? "4 3" : undefined} /><text x={sx(t)} y={R.length * row + 20} fontSize="9" textAnchor="middle" fill="#59636e">{t.toFixed(1)}</text></g>)}
        {R.map((r, i) => { const y = 10 + i * row; return (
          <g key={r.id}>
            <text x={x0 - 8} y={y + 4} fontSize="10" textAnchor="end" fill="#1f2328" fontWeight={r.passes ? 700 : 400}>{NAME[r.id] ?? r.id.replace("lg_", "loss grid ")}</text>
            <line x1={sx(r.m3a_ci[0])} x2={sx(r.m3a_ci[1])} y1={y} y2={y} stroke={GC[r.group]} strokeWidth={2} />
            <circle cx={sx(r.m3a_within_prompt)} cy={y} r={4} fill={GC[r.group]} />
            <text x={x1 + 10} y={y + 4} fontSize="9.5" fill="#1f2328">{f2(r.m3a_within_prompt)} · {r.passes ? "passes" : `fails ${r.m1_description_auc < 0.9 ? "M1" : "M2"}`}</text>
          </g>); })}
      </svg>
      <p className="small muted"><i className="dot" style={{ background: GC.main }} />main judges <i className="dot" style={{ background: GC["earlier ladder runs"] }} />earlier ladder runs <i className="dot" style={{ background: GC["loss grid (500 series, 2 epochs)"] }} />loss-balance grid · bold = passes M1 and M2 · dashed line = chance</p>
    </div>
  );
}

function PickBars() {
  const order = ["27b", "v3_10k", "v4", "big_v6", "untrained", "random"], max = S.mean_pick["27b"];
  const lab: Record<string, string> = { "27b": "27B’s own pick (best possible)", random: "random pick", ...NAME };
  return (
    <div className="card">
      {order.map((k) => (
        <div key={k} style={{ display: "grid", gridTemplateColumns: "230px 1fr 60px", alignItems: "center", gap: 10, margin: "6px 0" }}>
          <span className="small">{lab[k]}</span>
          <div style={{ background: "#f1f3f5", borderRadius: 4, height: 14 }}><div style={{ width: `${(100 * S.mean_pick[k]) / max}%`, height: 14, borderRadius: 4, background: S.colors[k] ?? "#adb5bd" }} /></div>
          <span className="small">{S.mean_pick[k].toFixed(3)}</span>
        </div>))}
      <p className="small muted">Mean 27B score of the drawing each judge prefers, over {S.n_prompts} prompts with 3 or 4 drawings each. Same pick as the 27B: {S.judges.map((j) => `${NAME[j]} ${pct(S.hit_rate[j])}`).join(" · ")}.</p>
    </div>
  );
}

function PreferredGrid() {
  const who = ["27b", "v3_10k", "v4", "big_v6", "untrained"];
  const short: Record<string, string> = { "27b": "27B", v3_10k: "v3_10k", v4: "v4", big_v6: "big_v6", untrained: "untrained" };
  return (
    <div className="pgrid">
      {S.grid.map((g, r) => (
        <div className="card" key={r}>
          <p className="small"><strong>{r + 1}.</strong> {g.instruction.length > 150 ? g.instruction.slice(0, 150) + "…" : g.instruction}</p>
          <div className="prow">
            {g.drawings.map((d) => {
              const by = who.filter((w) => g.pick[w] === d.name);
              return (
                <figure key={d.name} className={by.includes("27b") ? "best" : ""}>
                  <img src={d.img} alt={`drawing with 27B score ${f2(d.p27)}`} />
                  <figcaption className="small">27B <b>{f2(d.p27)}</b></figcaption>
                  <div className="badges">{by.map((w) => <span key={w} className="badge" style={{ background: S.colors[w] }}>{short[w]}</span>)}</div>
                </figure>);
            })}
          </div>
        </div>))}
    </div>
  );
}

export default function Page() {
  const c = S.caveat;
  return (
    <main className="viz">
      <header className="hero">
        <p className="eyebrow">SVG Drawer</p>
        <h1>Teaching a tiny model to draw SVG, with a judge it cannot fool</h1>
        <p className="lead">
          A 0.8B language model learns to write SVG drawings from a text prompt with reinforcement learning (GRPO). The reward comes from a second 0.8B model, a custom
          judge that answers one question: is the subject of the drawing readable? This page shows the idea, the naive first judge and why it fails, the metrics we now use
          to train a better one, and which drawings each judge prefers.
        </p>
        <TabNav current="home" />
        <p className="note">All labels come from models, not people: the reference is a large model, Qwen3.8-27B (“the 27B”). Test sets are small; read the intervals.</p>
        <nav className="toc"><a href="#idea">1. The idea</a><a href="#naive">2. The naive judge</a><a href="#caveat">3. The caveat</a><a href="#metrics">4. New metrics</a><a href="#grid">5. Preferred drawings</a><a href="#next">6. Next</a></nav>
      </header>

      <section id="idea">
        <h2>1. The idea: GRPO with a custom judge</h2>
        <p>GRPO needs a score for every drawing the policy makes, thousands of times per training run. A large model would be the obvious judge, but the 27B scores about one drawing per second
          on our 16 GB GPU, far too slow inside a training loop. So we train a small judge of the same size as the policy (Qwen3.5-0.8B with a LoRA adapter) and keep the 27B for checking only.</p>
        <Flow />
        <div className="def"><b className="k">What matters for GRPO.</b> The reward is only compared inside a prompt’s group of 8 drawings. A judge that is badly calibrated across prompts
          is fine; a judge that shuffles the drawings of one prompt is useless, and a judge that gives all 8 drawings almost the same score turns tiny differences into full-size pushes, that is, noise.</div>
      </section>

      <section id="naive">
        <h2>2. The naive approach: train the judge on constructed examples</h2>
        <p>There are no human scores for drawings, so the first judge learned from examples we can build automatically from about 40,000 human-made SVGs: the finished drawing must
          beat the same drawing with parts removed, a noisy version, a plain shape, and a drawing of another subject. Each drawing becomes a ladder of increasingly complete steps.</p>
        <Ladder />
        <div className="grid3" style={{ marginTop: 12 }}>
          <div className="card"><p className="label">Held-out ladders</p><h3>{f2(m("v3_10k", "m2_order"))}</h3><p className="small">share of step pairs in the right order (untrained: {f2(m("untrained", "m2_order"))})</p></div>
          <div className="card"><p className="label">Plain shape → finished</p><h3>{f2(m("v3_10k", "m2_p_null"))} → {f2(m("v3_10k", "m2_p_positive"))}</h3><p className="small">mean score at both ends of the ladder</p></div>
          <div className="card"><p className="label">Reads the description</p><h3>{f2(m("v3_10k", "m1_description_auc"))}</h3><p className="small">own description vs another drawing’s (AUC)</p></div>
        </div>
        <p className="small muted">On its own test, the first trained judge looks ready to be a reward.</p>
      </section>

      <section id="caveat">
        <h2>3. The caveat: on the policy’s real drawings, the judge is fooled</h2>
        <p>The drawings that matter are the policy’s own. On {c.n} drawings of the starting policy (120 held-out prompts), the 27B gives a mean score of {f2(c.mean_p27)}: almost all are poor.
          The ladder judge gives them {f2(c.mean_p08.v3_10k)} on average. {c.n_hi} drawings score above 0.8 for the judge, and the 27B rejects {pct(c.hi_rejected)} of them (score below 0.1).
          A policy trained against this judge would learn to produce exactly these.</p>
        <div className="favs">{c.favourites.map((d, i) => (
          <figure key={i} className="card"><img src={d.img} alt={d.instruction.slice(0, 80)} /><figcaption className="small">judge <b style={{ color: S.colors.v3_10k }}>{f2(d.p08)}</b> · 27B <b style={{ color: S.colors["27b"] }}>{f2(d.p27)}</b><br /><span className="muted">{d.instruction.slice(0, 70)}…</span></figcaption></figure>))}</div>
        <p className="small muted">The ladder judge’s 12 favourite drawings (one per prompt). Bold, flat, centred shapes pass for “finished”.</p>
        <div className="def"><b className="k">The obvious fixes made it worse.</b> Adding policy drawings the 27B rejected as negatives (v4), or six times more data (big_v6), taught the judge to reject almost
          everything: mean scores {f2(c.mean_p08.v4)} and {f2(c.mean_p08.big_v6)} on the policy’s drawings. No false accepts, but also no signal for GRPO: most drawings of a prompt get the same score of about 0.
          And our first agreement metric, the correlation with the 27B over all drawings, ranked the untrained model first; it measured something GRPO never uses.</div>
      </section>

      <section id="metrics">
        <h2>4. New metrics for the trained judge</h2>
        <div className="grid2">
          <div className="card"><p className="label">Requirements</p>
            <p className="small"><b>M1 · reads the description.</b> A finished drawing is scored under its own description and under three others; AUC between the two. Bar: 0.90.</p>
            <p className="small"><b>M2 · orders the ladder.</b> On held-out ladders, every step must score below every later step (share of pairs). Bar: 0.90. The ends may sit at 0.4 and 0.6; 0 and 1 are preferred, not required.</p></div>
          <div className="card"><p className="label">Objective</p>
            <p className="small"><b>M3a · picks what the 27B picks.</b> Among pairs of drawings of the same prompt that the 27B clearly separates (scores at least 0.1 apart), the share the judge orders the same way.
              This is exactly the comparison GRPO makes.</p>
            <p className="small"><b>M3b · what its pick is worth.</b> 27B score of the judge’s favourite drawing per prompt, scaled so a random pick is 0 and the 27B’s own pick is 1.</p></div>
        </div>
        <div className="tablewrap"><table><thead><tr><th>Judge</th><th>M1</th><th>M2</th><th>M3a</th><th>M3b</th><th>Near-ties</th></tr></thead><tbody>
          {S.judges.map((j) => <tr key={j}><td><i className="dot" style={{ background: S.colors[j] }} />{NAME[j]}</td>
            <td>{f2(m(j, "m1_description_auc"))}<br /><span className="muted small">{ci(j, "m1_ci")}</span></td>
            <td>{f2(m(j, "m2_order"))}<br /><span className="muted small">{ci(j, "m2_order_ci")}</span></td>
            <td><b>{f2(m(j, "m3a_within_prompt"))}</b><br /><span className="muted small">{ci(j, "m3a_ci")}</span></td>
            <td>{f2(m(j, "m3b_best_of_n_gain"))}<br /><span className="muted small">{ci(j, "m3b_ci")}</span></td>
            <td>{S.ties[j].near_ties} / {S.ties[j].pairs}</td></tr>)}
        </tbody></table></div>
        <p className="small muted">M1 / M2: 78 held-out ladders. M3a / M3b: the starting policy’s drawings, 4 per prompt; only {S.ties.v3_10k.pairs} pairs are clearly separated by the 27B, hence the wide 95% intervals.
          Near-ties: separated pairs where the judge’s two scores differ by less than 0.01, a coin flip for GRPO.</p>
        <p>Of these four, the ladder judge is the only one that passes both requirements and whose M3a interval stays above chance. The untrained model orders pairs reasonably but gives everything 0.9 and often picks the wrong winner;
          big_v6 ties {S.ties.big_v6.near_ties} of {S.ties.big_v6.pairs} pairs at about 0. Over every earlier judge we trained:</p>
        <AllJudges />
      </section>

      <section id="grid">
        <h2>5. Which drawing does each judge prefer?</h2>
        <p>For each prompt the starting policy made 4 drawings. Here, for prompts where the 27B clearly prefers one drawing (green frame), is the drawing each judge would pick, that is, the one GRPO would reinforce. The bars cover all prompts; the grid shows the 10 prompts with the clearest 27B preference, an easier subset than average.</p>
        <PickBars />
        <p className="small"><span className="badge" style={{ background: S.colors["27b"] }}>27B</span> <span className="badge" style={{ background: S.colors.v3_10k }}>v3_10k</span> <span className="badge" style={{ background: S.colors.v4 }}>v4</span> <span className="badge" style={{ background: S.colors.big_v6 }}>big_v6</span> <span className="badge" style={{ background: S.colors.untrained }}>untrained</span> = that judge’s pick for the prompt. Drawings sorted by 27B score.</p>
        <PreferredGrid />
      </section>

      <section id="next">
        <h2>6. Next: a loop between the judge and the policy</h2>
        <ol className="bullets">
          <li><b>Judge.</b> Trained on constructed examples plus policy drawings the 27B accepted or rejected (its decisions label pairs; its raw score is never a target). Must pass M1 and M2.</li>
          <li><b>Policy.</b> GRPO against that judge.</li>
          <li><b>Check.</b> The new policy draws 8 drawings per held-out prompt; the 27B scores them; M3a says how much the policy fooled the judge, and the mean 27B score says whether the policy really improved.</li>
          <li><b>Retrain the judge</b> on the new policy’s mistakes, and repeat, for at least five policy generations.</li>
        </ol>
        <div className="def"><b className="k">Caveats.</b> The 27B is the only reference, so the loop optimises agreement with it, blind spots included. M3a rests on few pairs today (70). The two requirements are easy for any trained judge,
          so they guard against collapse rather than push toward the 27B. About a week of GPU time per full loop on one 16 GB card.</div>
      </section>

      <footer className="small muted">Code and experiment log: <code>ruler/JUDGE_LOOP_PLAN.md</code>, <code>ruler/JUDGE_HYPOTHESES.md</code>. Earlier work: see the Exploration and Judging tabs.</footer>
    </main>
  );
}
