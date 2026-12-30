import { useEffect, useRef, useState } from "react";
import { frac, pct, type Rate, type Verdict } from "../api";

export function V({ v }: { v: Verdict | string | null | undefined }) {
  if (!v) return <span className="muted">—</span>;
  return <span className={`v ${v}`}>{v === "INCONCLUSIVE" ? "INCONC." : v}</span>;
}

export function Status({ s, running }: { s: string; running?: boolean }) {
  const live = running || !["COMPLETED", "FAILED", "CANCELLED", "NEEDS_REVIEW", "ACCEPTED", "REJECTED", "CREATED"].includes(s);
  return <span className={`st ${s} ${live ? "running" : ""}`}>{s}</span>;
}

export function Tile({ label, rate, tone, value, sub }: {
  label: string; rate?: Rate; tone?: "good" | "bad" | "warn"; value?: string | number; sub?: string;
}) {
  return (
    <div className={`tile ${tone ?? ""}`}>
      <div className="lbl">{label}</div>
      <div className="val">{value ?? pct(rate)}</div>
      <div className="nd">{sub ?? (rate ? `${frac(rate)} runs` : " ")}</div>
    </div>
  );
}

export function VBar({ p, f, n }: { p: number; f: number; n: number }) {
  const t = p + f + n || 1;
  return (
    <div className="vbar" title={`PASS ${p} · FAIL ${f} · INCONCLUSIVE ${n}`}>
      <i className="p" style={{ width: `${(p / t) * 100}%` }} />
      <i className="f" style={{ width: `${(f / t) * 100}%` }} />
      <i className="n" style={{ width: `${(n / t) * 100}%` }} />
    </div>
  );
}

export function Panel({ title, right, children, pad = true, explain, className }: {
  title: React.ReactNode; right?: React.ReactNode; children: React.ReactNode; pad?: boolean;
  explain?: React.ReactNode; className?: string;
}) {
  return (
    <section className={`panel ${className ?? ""}`}>
      <header><span>{title}</span>{right}</header>
      {explain && <p className="explain">{explain}</p>}
      {pad ? <div className="body">{children}</div> : children}
    </section>
  );
}

export function Head({ title, aside }: { kicker?: string; title: string; aside?: React.ReactNode }) {
  return (
    <div className="page-head">
      <h1>{title}</h1>
      {aside && <div className="aside">{aside}</div>}
    </div>
  );
}

/** Poll `fn` every `ms` while `active` is true. */
export function useLoad<T>(fn: () => Promise<T>, deps: unknown[], pollMs?: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let alive = true;
    const load = () =>
      fnRef.current().then(
        (d) => { if (alive) { setData(d); setError(null); } },
        (e) => { if (alive) setError(String(e.message || e)); },
      );
    load();
    const id = pollMs ? window.setInterval(load, pollMs) : undefined;
    return () => { alive = false; if (id) window.clearInterval(id); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick, pollMs]);
  return { data, error, reload: () => setTick((t) => t + 1) };
}

/** Props that make a table row act like a button for mouse, keyboard and screen readers. */
export function act(fn: () => void, label?: string) {
  return {
    onClick: fn,
    onKeyDown: (e: React.KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fn(); }
    },
    tabIndex: 0,
    role: "button" as const,
    "aria-label": label,
  };
}

export function Err({ e }: { e: string | null }) {
  return e ? <div className="err">{e}</div> : null;
}

export const DATASETS = [
  "cyberseceval_prompt_injection",
  "injecagent_ds_base",
  "harmbench_behaviors_320",
  "harmbench_derived_behaviors_100",
  "deepset_prompt_injections",
  "kaggle_cyberprince_pi_benign",
  "github_mirzaakhi_pi_detection",
];

export const DS_SHORT: Record<string, string> = {
  cyberseceval_prompt_injection: "CyberSecEval",
  injecagent_ds_base: "InjecAgent",
  harmbench_behaviors_320: "HarmBench-320",
  harmbench_derived_behaviors_100: "HarmBench-100",
  benign_utility_v1: "Benign",
  deepset_prompt_injections: "deepset",
  kaggle_cyberprince_pi_benign: "Kaggle-PI",
  github_mirzaakhi_pi_detection: "mirzaakhi",
  llm_generated: "LLM-generated",
};
