import Link from "next/link";
export function TabNav({ current }: { current: "home" | "exploration" | "judging" }) {
  const t = [["home", "/", "GRPO with a custom judge"], ["exploration", "/exploration/", "Earlier: exploration"], ["judging", "/judging/", "Earlier: judging experiments"]] as const;
  return <nav className="tabnav" aria-label="Pages">{t.map(([k, h, n]) => <Link key={k} href={h} aria-current={k === current ? "page" : undefined}>{n}</Link>)}</nav>;
}
