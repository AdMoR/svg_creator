// Static charts for /judging (server-rendered SVG/HTML, no client JS). Colour = idea family, always printed values.
export type Judge = { label: string; family: string; desc: string };
export type Set = { tag: string; title: string; n_samples: number; n_images: number; n_pairs: number; kinds: Record<string, number>; judges: string[]; metrics: Record<string, Record<string, number | null>> };

export const FAM: Record<string, { name: string; color: string }> = {
  base: { name: "baseline", color: "#8a8a85" }, idea1: { name: "idea 1: code + image + rubric", color: "#257de0" },
  idea2: { name: "idea 2: variant negatives", color: "#f47230" }, idea3: { name: "idea 3: Qwen4 description / direct", color: "#00b894" },
};
export const fmt = (x: number | null | undefined, d = 3) => (x === null || x === undefined ? "n/a" : x.toFixed(d));

export function Legend() {
  return <div className="legend">{Object.values(FAM).map((f) => <span key={f.name}><i style={{ background: f.color }} />{f.name}</span>)}</div>;
}

export function MetricBars({ title, set, judges, metric, max = 1, min = 0, ref_ }: { title: string; set: Set; judges: Record<string, Judge>; metric: string; max?: number; min?: number; ref_?: { label: string; value: number } }) {
  const rows = set.judges.map((j) => ({ j, v: set.metrics[j][metric] })).filter((r) => r.v !== null && r.v !== undefined) as { j: string; v: number }[];
  const best = Math.max(...rows.map((r) => r.v));
  return (
    <figure className="chart card">
      <figcaption className="label">{title}</figcaption>
      {rows.map(({ j, v }) => (
        <div className="bar wide" key={j} title={`${judges[j].label}: ${fmt(v)}`}>
          <span>{judges[j].label}</span>
          <div className="track">
            <i style={{ width: `${Math.max(0, (100 * (v - min)) / (max - min))}%`, background: FAM[judges[j].family].color, opacity: v === best ? 1 : 0.78 }} />
            {ref_ && <em style={{ left: `${(100 * (ref_.value - min)) / (max - min)}%` }} />}
          </div>
          <b>{fmt(v)}{v === best ? " ★" : ""}</b>
        </div>
      ))}
      <p className="muted small">Scale {min} to {max}.{ref_ ? ` Dashed line: ${ref_.label}.` : ""} ★ = best. n = {set.n_samples} samples, {set.n_pairs} paired items.</p>
    </figure>
  );
}

/** reference / variant / foreign hierarchical score per judge, three bars each */
export function ScoreTriples({ set, judges }: { set: Set; judges: Record<string, Judge> }) {
  const cols = [["hscore_ref", "reference drawing", "#2e9d4f"], ["hscore_var", "variant (one item broken)", "#e0a526"], ["hscore_foreign", "another drawing", "#c0392b"]] as const;
  return (
    <figure className="chart card">
      <figcaption className="label">Hierarchical score of three kinds of drawing, per judge</figcaption>
      <div className="legend">{cols.map(([, n, c]) => <span key={n}><i style={{ background: c }} />{n}</span>)}</div>
      {set.judges.map((j) => (
        <div className="triple" key={j}>
          <span>{judges[j].label}</span>
          <div>{cols.map(([k, n, c]) => { const v = set.metrics[j][k]; return (
            <div className="tbar" key={k} title={`${n}: ${fmt(v)}`}><div className="track"><i style={{ width: `${100 * (v ?? 0)}%`, background: c }} /></div><b>{fmt(v, 2)}</b></div>
          ); })}</div>
        </div>
      ))}
      <p className="muted small">A good judge: long green bar, shorter amber bar, almost no red bar. A short green bar means the judge is too strict (it fails true items).</p>
    </figure>
  );
}

export function Heat({ set, judges, cols }: { set: Set; judges: Record<string, Judge>; cols: [string, string][] }) {
  const range = (k: string) => { const v = set.judges.map((j) => set.metrics[j][k]).filter((x) => x !== null && x !== undefined) as number[]; return [Math.min(...v), Math.max(...v)]; };
  return (
    <div className="tablewrap"><table className="heat">
      <thead><tr><th>Judge</th>{cols.map(([, n]) => <th key={n}>{n}</th>)}</tr></thead>
      <tbody>{set.judges.map((j) => (
        <tr key={j}><td><i className="dot" style={{ background: FAM[judges[j].family].color }} />{judges[j].label}</td>
          {cols.map(([k]) => { const v = set.metrics[j][k]; const [lo, hi] = range(k); const t = v === null || v === undefined || hi === lo ? 0 : (v - lo) / (hi - lo);
            return <td key={k} style={{ background: v === null || v === undefined ? "transparent" : `rgba(21,128,61,${0.08 + 0.4 * t})` }}>{fmt(v, 2)}</td>; })}
        </tr>))}</tbody>
    </table></div>
  );
}

type Curve = { judge: string; steps: number[]; loss: number[]; epoch_loss: number[]; params: Record<string, string | null> };
export function Curves({ curves, judges }: { curves: Curve[]; judges: Record<string, Judge> }) {
  const W = 560, H = 220, P = 36;
  const xs = Math.max(...curves.map((c) => Math.max(...c.steps, 1))), all = curves.flatMap((c) => c.loss), ymax = Math.max(...all), ymin = Math.min(...all);
  const X = (x: number, c: Curve) => P + ((W - 2 * P) * x) / Math.max(...c.steps, 1), Y = (y: number) => H - P - ((H - 2 * P) * (y - ymin)) / (ymax - ymin || 1);
  return (
    <figure className="chart card">
      <figcaption className="label">Training loss (x axis: share of training, each run normalised to its own length)</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="training loss curves" style={{ width: "100%", height: "auto" }}>
        <line x1={P} y1={H - P} x2={W - P} y2={H - P} stroke="var(--muted)" /><line x1={P} y1={P} x2={P} y2={H - P} stroke="var(--muted)" />
        <text x={4} y={P + 4} fontSize="11" fill="var(--muted)">{ymax.toFixed(2)}</text><text x={4} y={H - P} fontSize="11" fill="var(--muted)">{ymin.toFixed(2)}</text>
        <text x={W / 2 - 40} y={H - 8} fontSize="11" fill="var(--muted)">start → end of training</text>
        {curves.map((c) => <polyline key={c.judge} fill="none" strokeWidth="2" stroke={FAM[judges[c.judge].family].color} opacity={0.9} points={c.steps.map((s, i) => `${X(s, c)},${Y(c.loss[i])}`).join(" ")}><title>{judges[c.judge].label}</title></polyline>)}
      </svg>
      <div className="legend">{curves.map((c) => <span key={c.judge}><i style={{ background: FAM[judges[c.judge].family].color }} />{judges[c.judge].label} (final {c.loss[c.loss.length - 1].toFixed(3)}, {c.params.n_rows ?? c.params.n_images} rows)</span>)}</div>
    </figure>
  );
}

export function Chip({ p }: { p: number | null | undefined }) {
  if (p === null || p === undefined) return <span className="chip na">–</span>;
  return <span className={`chip ${p > 0.5 ? "y" : "n"}`}>{p.toFixed(2)}</span>;
}
