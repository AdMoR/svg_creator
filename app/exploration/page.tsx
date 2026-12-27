import type { Metadata } from "next";
import Link from "next/link";
import { TabNav } from "@/components/TabNav";
import { Bars, Gallery, Grid, Probes, Tree } from "@/components/Exploration";
import data from "@/lib/exploration.json";

export const metadata: Metadata = {
  title: "SVG Drawer: what we explored",
  description: "Illustrated results of the SFT, GRPO, judge and sampling experiments.",
};

const f = (x: number) => x.toFixed(3);

export default function Page() {
  const { icons, probes, v0, v1, tree, grid } = data;
  const score = (b: { label: string; score: number }) => ({ label: b.label, value: b.score });
  const valid = (b: { label: string; valid: number }) => ({ label: b.label, value: b.valid });
  const pct = (x: number) => `${(100 * x).toFixed(0)}%`;

  return (
    <main className="viz">
      <header className="hero">
        <p className="eyebrow"><Link href="/">SVG Drawer</Link> · Exploration</p>
        <h1>What we tried, and what it drew</h1>
        <p className="lead">
          A 0.8B model learns to turn a sentence into an SVG. Here are the training recipes, judges, datasets and
          sampling settings we compared.
        </p>
        <p className="note">
          Every score is the share of rubric items passed, <strong>judged by models, with no human labels</strong>.
          Compare numbers inside one section only: judges, rubrics and test sets change between sections.
        </p>
        <TabNav current="exploration" />
        <nav className="toc">
          <a href="#icons">1. Simple icons</a><a href="#judge">2. The judge</a><a href="#rubrics">3. Harder drawings</a>
          <a href="#sampling">4. Sampling</a><a href="#next">5. Next</a>
        </nav>
      </header>

      <section id="icons">
        <h2>1. GRPO on simple icons</h2>
        <p>
          Reinforcement learning (GRPO) lifted the score from {f(icons.base)} (base model) to {f(icons.bars[4].score)}.
          Supervised fine-tuning (SFT) alone went the other way.
        </p>
        <Bars title="Teacher score, 119 test prompts" rows={icons.bars.map(score)} max={0.8} ref_={{ label: "base", value: icons.base }} format={f} />
        <div className="tablewrap"><table>
          <thead><tr><th>Option</th><th>What changed</th></tr></thead>
          <tbody>
            <tr><td>SFT only</td><td>Fine-tuning on 5k extra SVGs, no GRPO</td></tr>
            <tr><td>Run 1</td><td>GRPO with judge v1</td></tr>
            <tr><td>Run 2</td><td>Judge v2, plus false control statements in the reward</td></tr>
            <tr><td>Run 3</td><td>Adds a penalty on <code>&lt;text&gt;</code></td></tr>
            <tr><td>Run 4 (preferred)</td><td>Weighted rubric and judge v3. Ties run 2, uses no <code>&lt;text&gt;</code>, and the judge agrees better with the teacher</td></tr>
          </tbody>
        </table></div>
        <h3 className="sub">Base vs run 4 on six random test prompts</h3>
        <p className="muted small">The quote is a short summary; the models received the longer prompt below each row.</p>
        <Gallery examples={icons.examples} />
      </section>

      <section id="judge">
        <h2>2. Can we trust the judge?</h2>
        <p>
          We tested three verifiers on {probes.n.toLocaleString("en-US")} statements about synthetic scenes, where the
          truth is known exactly. The small judge that gives the reward is the weakest, mostly on <strong>counting</strong> and
          <strong> positions</strong>. It is judge v3; v4 added training data for this but was not re-tested.
        </p>
        <Probes categories={probes.categories} overall={probes.overall} />
        <h3 className="sub">Counting statements the small judge got wrong</h3>
        <div className="shots three">
          {probes.misses.map((m) => (
            <figure key={m.statement + m.img.slice(-20)}>
              <img src={m.img} alt="Synthetic scene of coloured shapes" />
              <figcaption>“{m.statement}”<br />Truth: <b>{m.truth ? "yes" : "no"}</b> · judge: <b>{m.judge ? "yes" : "no"}</b></figcaption>
            </figure>
          ))}
        </div>
      </section>

      <section id="rubrics">
        <h2>3. Harder drawings, hierarchical rubrics</h2>
        <p>
          Rubrics became trees: overall layout, then objects, then details. A detail only counts if its parents pass,
          so a correct colour on a missing object earns nothing.
        </p>
        <Tree {...tree} />

        <h3 className="sub">First attempt: sentence_svg_10k (used by mistake)</h3>
        <p>GRPO straight from the base model did best. A small SFT step (204 examples) before it held it back.</p>
        <div className="grid2">
          <Bars title="Score (test)" rows={v0.bars.map(score)} max={1} format={f} />
          <Bars title="Valid SVG (test)" rows={v0.bars.map(valid)} max={1} format={pct} />
        </div>
        <Gallery examples={v0.examples} />

        <h3 className="sub">Second attempt: ColorSVG-100K</h3>
        <p>
          Here SFT mostly produced files that ran into the length limit, so many do not render. GRPO has <strong>not</strong> been
          evaluated on this dataset yet.
        </p>
        <div className="grid2">
          <Bars title="Score (test)" rows={v1.bars.map(score)} max={1} format={f} />
          <Bars title="Valid SVG (test)" rows={v1.bars.map(valid)} max={1} format={pct} />
        </div>
        <Gallery examples={v1.examples} />
        <p className="muted small">Base and SFT sampled at temperature 0.7, 2 samples per prompt; the first sample is shown.</p>
      </section>

      <section id="sampling">
        <h2>4. Sampling settings matter</h2>
        <p>
          Same model, different temperature and repetition penalty, 120 training prompts (ColorSVG rubrics). Darker means a
          higher score. Each model was shaded on its own scale.
        </p>
        <div className="grid2">{grid.map((g) => <Grid key={g.label} {...g} />)}</div>
        <ul className="bullets">
          <li>The base model likes temperature 0.7 with a light penalty (1.05).</li>
          <li>At low temperature, SFT 10k needs a stronger penalty (1.2), which cuts down truncation.</li>
          <li>These settings are not confirmed on test prompts, and re-running one setting can move the score by about 0.015.</li>
        </ul>
      </section>

      <section id="next">
        <h2>5. What comes next</h2>
        <ol className="bullets">
          <li>Run GRPO on the ColorSVG rubrics.</li>
          <li>Collect human labels to check the judge and the teacher.</li>
          <li>Re-test judge v4 on the synthetic scenes.</li>
        </ol>
      </section>

      <footer>
        <Link href="/">← How the pipeline works</Link>
        <p>Examples are random test prompts, not hand-picked. Reference drawings come from the datasets named above.</p>
      </footer>
    </main>
  );
}
