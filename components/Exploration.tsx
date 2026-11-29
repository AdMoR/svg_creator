// Static, server-rendered charts for /exploration. Hover tooltips use the native title attribute; every value is also printed.
type Row = { label: string; value: number };
type Example = { text: string; full?: string; cells: { label: string; img: string | null; score: number | null }[] };

export function Bars({ title, rows, max, format, ref_ }: { title: string; rows: Row[]; max: number; format: (x: number) => string; ref_?: Row }) {
  return (
    <figure className="chart card">
      <figcaption className="label">{title}</figcaption>
      {rows.map((r) => (
        <div className="bar" key={r.label} title={`${r.label}: ${format(r.value)}`}>
          <span>{r.label}</span>
          <div className="track">
            <i style={{ width: `${(100 * r.value) / max}%` }} />
            {ref_ && <em style={{ left: `${(100 * ref_.value) / max}%` }} />}
          </div>
          <b>{format(r.value)}</b>
        </div>
      ))}
      <p className="muted small">Scale 0 to {max}.{ref_ ? ` Vertical line: ${ref_.label} (${format(ref_.value)}).` : ""}</p>
    </figure>
  );
}

export function Gallery({ examples }: { examples: Example[] }) {
  return (
    <div className="gallery">
      {examples.map((e, i) => (
        <div key={i} className="card">
          <blockquote className="small">{e.text}</blockquote>
          <div className="shots" style={{ gridTemplateColumns: `repeat(${e.cells.length}, minmax(${e.cells.length > 3 ? 104 : 0}px, 1fr))` }}>
            {e.cells.map((c) => (
              <figure key={c.label}>
                {c.img ? <img src={c.img} alt={`${c.label} drawing`} /> : <div className="broken small">invalid SVG</div>}
                <figcaption>{c.label}{c.score !== null && <><br /><b>{c.score.toFixed(2)}</b></>}</figcaption>
              </figure>
            ))}
          </div>
          {e.full && <details><summary>Full prompt given to the model</summary><p className="small muted">{e.full}</p></details>}
        </div>
      ))}
    </div>
  );
}

const verifiers = [
  { key: "haiku", name: "Claude Haiku" },
  { key: "teacher", name: "27B teacher" },
  { key: "judge", name: "Small judge v3" },
] as const;
type Acc = Record<(typeof verifiers)[number]["key"], number>;

export function Probes({ categories, overall }: { categories: (Acc & { label: string })[]; overall: Acc }) {
  return (
    <figure className="chart card">
      <figcaption className="label">Accuracy by statement type (scale 0 to 100%)</figcaption>
      <div className="legend">
        {verifiers.map((v) => <span key={v.key}><i className={v.key} />{v.name} · {(100 * overall[v.key]).toFixed(1)}% overall</span>)}
      </div>
      {categories.map((c) => (
        <div className="group" key={c.label}>
          <span>{c.label}</span>
          <div>
            {verifiers.map((v) => (
              <div className="bar thin" key={v.key} title={`${v.name}, ${c.label}: ${(100 * c[v.key]).toFixed(1)}%`}>
                <div className="track"><i className={v.key} style={{ width: `${100 * c[v.key]}%` }} /></div>
                <b>{(100 * c[v.key]).toFixed(0)}%</b>
              </div>
            ))}
          </div>
        </div>
      ))}
    </figure>
  );
}

export function Tree({ instruction, items, img }: { instruction: string; img: string | null; items: { text: string; level: number; parent: number }[] }) {
  const node = (i: number) => {
    const kids = items.map((x, k) => (x.parent === i ? k : -1)).filter((k) => k >= 0);
    return (
      <li key={i}>
        <span className="pill">L{items[i].level}</span> {items[i].text}
        {kids.length > 0 && <ul>{kids.map(node)}</ul>}
      </li>
    );
  };
  return (
    <div className="card example">
      <div>
        {img && <img src={img} alt="Reference drawing" />}
        <blockquote className="small">{instruction}</blockquote>
      </div>
      <ul className="tree">{items.map((x, k) => (x.parent < 0 ? node(k) : null))}</ul>
    </div>
  );
}

type Cell = { t: number; rp: number; score: number; valid: number; truncated: number };

export function Grid({ label, cells }: { label: string; cells: Cell[] }) {
  const ts = [...new Set(cells.map((c) => c.t))].sort((a, b) => a - b);
  const rps = [...new Set(cells.map((c) => c.rp))].sort((a, b) => a - b);
  const max = Math.max(...cells.map((c) => c.score));
  const min = Math.min(...cells.map((c) => c.score));
  return (
    <figure className="chart card">
      <figcaption className="label">{label}: score</figcaption>
      <table className="heat">
        <thead><tr><th>temp. \ penalty</th>{rps.map((r) => <th key={r}>{r}</th>)}</tr></thead>
        <tbody>
          {ts.map((t) => (
            <tr key={t}>
              <th>{t}</th>
              {rps.map((rp) => {
                const c = cells.find((x) => x.t === t && x.rp === rp)!;
                const k = (c.score - min) / (max - min);
                return (
                  <td key={rp} className={k > 0.55 ? "hi" : ""} style={{ background: `color-mix(in oklab, var(--s1) ${Math.round(8 + 92 * k)}%, var(--card))` }}
                    title={`temperature ${t}, penalty ${rp}: score ${c.score.toFixed(3)}, valid ${(100 * c.valid).toFixed(0)}%, truncated ${(100 * c.truncated).toFixed(0)}%`}>
                    {c.score.toFixed(3).slice(1)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}
