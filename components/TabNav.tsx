import Link from "next/link";
export function TabNav({ current }: { current: "home" | "exploration" | "judging" | "loop" }) {
  const t = [["home", "/", "Overview"], ["exploration", "/exploration/", "Exploration"], ["judging", "/judging/", "Judging experiments"], ["loop", "/judge-loop/", "Judge loop"]] as const;
  return <nav className="tabnav" aria-label="Pages">{t.map(([k, h, n]) => <Link key={k} href={h} aria-current={k === current ? "page" : undefined}>{n}</Link>)}</nav>;
}
