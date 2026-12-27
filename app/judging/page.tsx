import type { Metadata } from "next";
import { TabNav } from "@/components/TabNav";
import { Chip, Curves, FAM, Heat, Legend, MetricBars, ScoreTriples, fmt, type Judge, type Set } from "@/components/Judging";
import data from "@/lib/judging.json";

export const metadata: Metadata = {
  title: "SVG Drawer: judging experiments",
  description: "Three ideas for grading SVG drawings better: code + image + rubric, contrastive variants, and description matching.",
};

const judges = data.judges as Record<string, Judge>;
const sets = data.sets as unknown as Set[];
const main = sets[0], withQ = sets.find((s) => s.tag.includes("qwen4")) ?? main;
const m = (s: Set, j: string, k: string) => s.metrics[j]?.[k] ?? null;
const delta = (a: number | null, b: number | null) => (a === null || b === null ? "n/a" : `${a - b >= 0 ? "+" : ""}${(a - b).toFixed(3)}`);
const small = (s: Set) => s.n_pairs < 150;

export default function Page() {
  const a = data.anatomy;
  const d = (s: Set, x: string, y: string, k: string) => delta(m(s, x, k), m(s, y, k));
  return (
    <main className="viz">
      <header className="hero">
        <p className="eyebrow">SVG Drawer · Judging experiments</p>
        <h1>Can we grade an SVG better?</h1>
        <p className="lead">
          The reward for our drawing model comes from a small judge (0.8B). We tested three ways to make that judge
          sharper, on the same drawings, and logged every run in MLflow.
        </p>
        <TabNav current="judging" />
        <p className="note">
          Labels come from <strong>rubrics written by a model and edits written by Qwen4-35B</strong>, not from people. Test sets are
          small (see n under each chart), so differences of a few points are noise. Read the shape of the results, not the third decimal.
        </p>
        <nav className="toc">
          <a href="#ideas">1. The three ideas</a><a href="#bench">2. The benchmark</a><a href="#results">3. Results</a><a href="#train">4. Training</a>
          <a href="#examples">5. Examples</a><a href="#verdict">6. What works</a><a href="#caveats">7. Caveats</a>
        </nav>
      </header>

      <section id="ideas">
        <h2>1. Three ideas</h2>
        <div className="grid3 ideas">
          <div className="card"><p className="label" style={{ color: FAM.idea1.color }}>Idea 1</p><h3>Everything in one prompt</h3>
            <p className="small">Send the rendered image, the SVG code and the whole rubric together. One pass grades every item, so each answer can use the others. Compared with and without the code.</p></div>
          <div className="card"><p className="label" style={{ color: FAM.idea2.color }}>Idea 2</p><h3>Contrast with edited drawings</h3>
            <p className="small">Qwen4-35B (4-bit) edits a drawing so one rubric item becomes false. The judge must score the original higher than the edit, on the same statement (contrastive loss, plus other-drawing and random-shape negatives).</p></div>
          <div className="card"><p className="label" style={{ color: FAM.idea3.color }}>Idea 3</p><h3>Describe, then check</h3>
            <p className="small">Qwen4 reads image + code and writes a precise level 1/2/3 description. Each rubric item is then checked against that text only. A direct Qwen4 judge (image + rubric) is the strong reference.</p></div>
        </div>
        <p className="muted small">Judges that start from the earlier judge v8: <em>item</em> judges see one statement at a time, <em>list</em> judges grade the whole rubric in one pass. “No training” rows reuse the v8 weights on the new format.</p>
        <div className="tablewrap"><table><thead><tr><th>Judge</th><th>Idea</th><th>What it is</th></tr></thead><tbody>
          {Object.entries(judges).map(([k, j]) => <tr key={k}><td><i className="dot" style={{ background: FAM[j.family].color }} />{j.label}</td><td>{FAM[j.family].name}</td><td>{j.desc}</td></tr>)}
        </tbody></table></div>
      </section>

      <section id="bench">
        <h2>2. The benchmark: one drawing, four kinds of image</h2>
        <p>Test drawings come from ColorSVG-100K, each with a hierarchical rubric (level 1 = overall, 2 = object, 3 = detail; a detail counts only if its object does). For each drawing we build four images with <em>known</em> labels:</p>
        <div className="card">
          <p className="small"><strong>Prompt:</strong> {a.prompt}</p>
          <div className="kinds">
            <figure><img src={a.ref} alt="reference" /><figcaption className="small"><b>Reference</b><br />every item is true</figcaption></figure>
            <figure><img src={a.var} alt="variant" /><figcaption className="small"><b>Qwen4 variant</b><br />{a.what}</figcaption></figure>
            <figure><img src={a.for} alt="foreign" /><figcaption className="small"><b>Another drawing</b><br />its level 2-3 items are false</figcaption></figure>
            <figure><img src={a.chaos} alt="chaos" /><figcaption className="small"><b>Random shapes</b><br />every item is false</figcaption></figure>
          </div>
          <p className="small muted">Target statement of the variant: “{a.statement}” (false in the variant). Other items of a variant are left unlabelled, because an edit can change them too.</p>
        </div>
      </section>

      <section id="results">
        <h2>3. Results</h2>
        <p className="muted">Each block defines the metric first, then shows it. Test sets: {sets.map((s) => `${s.title}: ${s.n_samples} samples, ${s.n_images} images, ${s.n_pairs} paired items`).join(" · ")}.</p>
        <Legend />
        {sets.slice(0, 2).map((s, si) => (
          <div key={s.tag}>
            <h3 className="sub">{s.title}</h3>
            <p className="small muted">{s.n_samples} samples · {s.n_images} images ({Object.entries(s.kinds).map(([k, v]) => `${v} ${k}`).join(", ")}) · {s.n_pairs} reference-vs-variant pairs{small(s) ? " · few pairs: wide error bars" : ""}</p>

            <div className="def"><b className="k">Item AUC.</b> Take every labelled (image, statement) pair. Pick one true and one false at random: item AUC is the chance the judge gives the true one a higher p(yes). 0.5 = guessing, 1 = perfect. It does not depend on a threshold.</div>
            <MetricBars title="Item AUC (true vs false statements)" set={s} judges={judges} metric="auc_items" min={0.5} max={1} />

            <div className="def"><b className="k">Reference beats variant.</b> Same statement, two images: the original and the Qwen4 edit that broke it. Score = share of pairs where the judge gives the original a higher p(yes) (ties count half). This is the contrastive test of idea 2, and the hardest one: the images differ by one edit.</div>
            <MetricBars title="Reference beats variant (paired accuracy)" set={s} judges={judges} metric="paired_acc_ref_vs_var" min={0.5} max={1} />

            <div className="def"><b className="k">Reference vs another drawing / vs random shapes.</b> Same AUC, but only between a reference and a clearly wrong image. Easy: a judge that fails here is broken.</div>
            <div className="grid2">
              <MetricBars title="AUC: reference vs another drawing" set={s} judges={judges} metric="auc_ref_vs_foreign" min={0.5} max={1} />
              {s.judges.some((j) => s.metrics[j].auc_ref_vs_chaos !== null && s.metrics[j].auc_ref_vs_chaos !== undefined) && <MetricBars title="AUC: reference vs random shapes" set={s} judges={judges} metric="auc_ref_vs_chaos" min={0.5} max={1} />}
            </div>

            <div className="def"><b className="k">Hierarchical score.</b> This is what the reward uses: share of rubric items that pass (p(yes) above 0.5) <em>and</em> whose parent also passes, per drawing, averaged. <b className="k">Rank accuracy</b> = share of drawings where the original scores higher than its variant.</div>
            <ScoreTriples set={s} judges={judges} />
            <MetricBars title="Rank accuracy: original scores above its variant (hierarchical score)" set={s} judges={judges} metric="hscore_rank_acc_ref_gt_var" min={0} max={1} />

            <div className="def"><b className="k">Balanced accuracy at 0.5.</b> Mean of the true-positive and true-negative rates when “yes” means p(yes) above 0.5. It checks calibration, which AUC ignores: a judge can rank well and still be too strict.</div>
            <MetricBars title="Balanced accuracy at threshold 0.5" set={s} judges={judges} metric="bal_acc" min={0.5} max={1} />
            {si === 0 && <><h3 className="sub">All metrics at a glance</h3>
              <Heat set={s} judges={judges} cols={[["auc_items", "item AUC"], ["paired_acc_ref_vs_var", "ref > variant"], ["auc_ref_vs_foreign", "ref vs other"], ["hscore_rank_acc_ref_gt_var", "rank acc."], ["bal_acc", "bal. acc."], ["hscore_ref", "score (ref)"]]} />
              <p className="muted small">Green shade = better within the column.</p></>}
          </div>
        ))}
      </section>

      <section id="train">
        <h2>4. Training logs</h2>
        <p>Each trained judge continues from judge v8 for 3 epochs on the same 100 training drawings (about 25 images each). Loss is the binary cross-entropy of yes/no answers (plus the contrastive term for “+ contrastive”). Lower is better, but losses are not comparable across formats: they average over different rows.</p>
        {data.train.length > 0 && <Curves curves={data.train as unknown as never} judges={judges} />}
        <div className="tablewrap"><table><thead><tr><th>Run</th><th>Images / rows</th><th>Contrastive pairs</th><th>Replay rows (v8)</th><th>Last epoch loss</th></tr></thead><tbody>
          {data.train.map((t) => <tr key={t.judge}><td>{judges[t.judge].label}</td><td>{t.params.n_images} / {t.params.n_rows}</td><td>{t.params.n_pairs ?? "–"}</td><td>{t.params.n_replay ?? "–"}</td><td>{fmt(t.epoch_loss[t.epoch_loss.length - 1])}</td></tr>)}
        </tbody></table></div>
      </section>

      <section id="examples">
        <h2>5. Same statement, original vs edit, every judge</h2>
        <p className="small muted">Numbers are p(yes). Green = “yes”, red = “no”. We want green on the original, red on the edit. The first four cases are where the judges disagree most; the last four are clear cases.</p>
        {data.examples.map((e) => (
          <div className="card" key={e.seed} style={{ margin: "14px 0" }}>
            <p className="small"><strong>Statement:</strong> “{e.statement}”<br /><span className="muted">Edit made by Qwen4: {e.what}</span></p>
            <div className="exgrid">
              <figure><img src={e.ref_img} alt="original" /><figcaption className="small">original</figcaption></figure>
              <figure><img src={e.var_img} alt="edited" /><figcaption className="small">edited (statement false)</figcaption></figure>
              <table className="small"><thead><tr><th>Judge</th><th>original</th><th>edit</th><th /></tr></thead><tbody>
                {main.judges.concat(withQ.judges.filter((j) => !main.judges.includes(j))).map((j) => { const pr = (e.p_ref as Record<string, number | null>)[j], pv = (e.p_var as Record<string, number | null>)[j];
                  return <tr key={j}><td><i className="dot" style={{ background: FAM[judges[j].family].color }} />{judges[j].label}</td><td><Chip p={pr} /></td><td><Chip p={pv} /></td><td>{pr !== null && pv !== null && pr !== undefined && pv !== undefined ? (pr > 0.5 && pv <= 0.5 ? "✓" : "✗") : ""}</td></tr>; })}
              </tbody></table>
            </div>
          </div>
        ))}
        {data.desc_example?.tree && <>
          <h3 className="sub">Idea 3: what the description says</h3>
          <p className="small">Qwen4 saw this drawing and its code and wrote the tree below; rubric items are then matched against this text alone. Prompt: “{data.desc_example.prompt}”. The description calls it a scuba mask: whatever it misreads, the matcher cannot recover.</p>
          <div className="card exgrid" style={{ gridTemplateColumns: "150px 1fr" }}>
            <img src={data.desc_example.img} alt="described drawing" />
            <ul className="dtree">{data.desc_example.tree.map((t, i) => <li key={i} style={{ paddingLeft: 14 * (t.level - 1) }}>{t.text}</li>)}</ul>
          </div>
        </>}
      </section>

      <section id="verdict">
        <h2>6. What works, what does not</h2>
        <p className="small muted">Computed from the tables above ({main.title.toLowerCase()}; {main.n_pairs} pairs). A gap under about 0.05 on this few pairs is not a finding.</p>
        <div className="verdicts">
          <div className={`verdict ${(m(main, "item_var", "paired_acc_ref_vs_var") ?? 0) > (m(main, "item_base", "paired_acc_ref_vs_var") ?? 0) ? "good" : "mixed"}`}>
            <b>Idea 2, variants as negatives.</b> Reference-beats-variant: {fmt(m(main, "item_base", "paired_acc_ref_vs_var"))} without variants, {fmt(m(main, "item_var", "paired_acc_ref_vs_var"))} with ({d(main, "item_var", "item_base", "paired_acc_ref_vs_var")}), {fmt(m(main, "item_con", "paired_acc_ref_vs_var"))} with the contrastive loss ({d(main, "item_con", "item_var", "paired_acc_ref_vs_var")} vs plain). Easy tasks (other drawings, random shapes) stay near the ceiling for everyone, so variants matter for the fine differences.
          </div>
          <div className={`verdict ${(m(main, "list_code", "auc_items") ?? 0) >= (m(main, "item_base", "auc_items") ?? 0) ? "good" : "mixed"}`}>
            <b>Idea 1, whole rubric in one pass.</b> Item AUC {fmt(m(main, "list_img", "auc_items"))} (image) and {fmt(m(main, "list_code", "auc_items"))} (image + code) vs {fmt(m(main, "item_base", "auc_items"))} for the one-statement judge. The code adds {d(main, "list_code", "list_img", "hscore_rank_acc_ref_gt_var")} to rank accuracy. Catch: p(yes) is poorly calibrated (balanced accuracy at 0.5 is {fmt(m(main, "list_code", "bal_acc"))}), so a threshold must be tuned before using it as a reward. Without training the format is worse than v8.
          </div>
          {m(withQ, "q4_desc", "auc_items") !== null && <div className="verdict bad">
            <b>Idea 3, description then matching.</b> Item AUC {fmt(m(withQ, "q4_desc", "auc_items"))}, below the trained 0.8B judges ({fmt(m(withQ, "item_base", "auc_items"))}) and below the direct Qwen4 check on the same set ({fmt(m(withQ, "q4_direct", "auc_items"))}). The description is a bottleneck: anything it misreads or omits fails the item. It is also about 100 times slower. Not worth it as a reward; it is useful to <em>write</em> rubrics from drawings.
          </div>}
          <div className="verdict mixed"><b>Qwen4 as a direct judge</b> has the best calibration (balanced accuracy {fmt(m(withQ, "q4_direct", "bal_acc"))}) but a lower ranking quality (item AUC {fmt(m(withQ, "q4_direct", "auc_items"))}) than the trained small judges, at tens of seconds per drawing.</div>
        </div>
      </section>

      <section id="caveats">
        <h2>7. Caveats</h2>
        <ul className="bullets small">
          <li>All labels come from models (Haiku wrote the rubrics, Qwen4 wrote the edits). No human checked the edits one by one.</li>
          <li>Judges are trained on rubrics of the same kind they are tested on (different drawings, same generator). Scores on other rubric styles may be lower.</li>
          <li>One training seed per judge. A 0.02 gap between two judges is inside the noise.</li>
          <li>Qwen4 judges only grade a subset (they take about a minute per image), so they are compared on the second block only.</li>
          <li>Per-item grades, images and a side-by-side gallery for every judge are in MLflow under <code>judge_cmp/eval</code> (run <code>compare_*</code>, artifact <code>gallery.html</code>); training curves under <code>judge_cmp/training</code>.</li>
        </ul>
      </section>
      <footer>Scripts: <code>scripts/cmp_*.py</code>, <code>src/svg_drawer/judgecmp/</code>. Data for this page: <code>scripts/build_judge_site_data.py</code>.</footer>
    </main>
  );
}
