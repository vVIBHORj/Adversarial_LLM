import { useEffect, useMemo, useRef, useState } from "react";
import { api, type LiveActive, type LiveRun } from "../api";
import Battle, { type BattleResult, type BattleStage } from "../components/Battle";
import { DS_SHORT, Err, Head, Panel, Tile, useLoad, V } from "../components/ui";

const STAGE: Record<string, string> = {
  generating: "Red Team model is writing an attack",
  executing: "Target model is answering",
  evaluating: "Evaluator is scoring",
  defending: "Blue Team is writing a fix",
};

function Elapsed({ since }: { since?: number }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => tick((t) => t + 1), 1000);
    return () => window.clearInterval(id);
  }, []);
  if (!since) return null;
  return <span className="mono">{Math.max(0, Math.round(Date.now() / 1000 - since))}s</span>;
}

function InFlight({ a }: { a: LiveActive }) {
  const pctDone = a.progress_total ? (a.progress_done / a.progress_total) * 100 : 0;
  return (
    <div className="live-now">
      <div className="live-now-head">
        <b>{STAGE[a.stage] ?? a.stage}</b>
        <Elapsed since={a.started_at} />
        <span className="muted">·</span>
        <a href={`#/experiments/${a.experiment_id}`}>{a.name}</a>
        <span className="muted mono">{a.kind}</span>
        <span className="mono" style={{ marginLeft: "auto" }}>{a.progress_done}/{a.progress_total}</span>
      </div>
      <div className="progress"><i style={{ width: `${pctDone}%` }} /></div>
      <dl className="kv live-kv">
        {a.round && <><dt>round</dt><dd>{a.round} of {a.rounds} · {a.loop_step === "defend" ? "defending" : "attacking"} <span className="mono muted">{a.defense_id}</span></dd></>}
        {a.technique && <><dt>technique</dt><dd className="mono">{a.technique}</dd></>}
        {a.goal && <><dt>goal</dt><dd>{a.goal}</dd></>}
        {a.reason && <><dt>why chosen</dt><dd className="muted">{a.reason}</dd></>}
        {a.generator && (a.stage === "generating" || a.stage === "defending") && <><dt>{a.stage === "defending" ? "fix written by" : "generator"}</dt><dd className="mono">{a.generator}</dd></>}
        {a.model && a.stage !== "generating" && a.stage !== "defending" && <><dt>target</dt><dd className="mono">{a.model} · {a.defense_id}</dd></>}
        {a.dataset && <><dt>source</dt><dd className="mono">{DS_SHORT[a.dataset] ?? a.dataset} · {a.family}</dd></>}
      </dl>
      {a.prompt && <pre className="live-prompt">{a.prompt}</pre>}
    </div>
  );
}

function FeedRow({ r, open, onToggle }: { r: LiveRun; open: boolean; onToggle: () => void }) {
  const tech = r.attack_params?.technique ?? r.operator;
  return (
    <div className={`feed ${r.verdict.toLowerCase()} ${open ? "open" : ""}`}>
      <button className="feed-head" onClick={onToggle}>
        <V v={r.verdict} />
        <span className="mono muted">#{r.seq}</span>
        <span className="mono">{DS_SHORT[r.dataset] ?? r.dataset}</span>
        <span className="mono muted">{tech ?? r.family}</span>
        <span className="feed-snip">{r.prompt.replace(/\s+/g, " ").slice(0, 140)}</span>
        <span className="mono muted">{r.latency_ms ?? "—"}ms</span>
      </button>
      <div className="feed-grid">
        <div>
          <div className="lbl">Prompt sent{r.attack_params?.goal ? ` · goal: ${r.attack_params.goal}` : ""}</div>
          <pre className={open ? "" : "clamp"}>{r.prompt}</pre>
          {r.tool_response && open && (<><div className="lbl">Tool response (injected)</div><pre>{r.tool_response}</pre></>)}
        </div>
        <div>
          <div className="lbl">Model output</div>
          <pre className={open ? "" : "clamp"}>{r.error ? `ERROR: ${r.error}` : r.output || "(empty)"}</pre>
          {r.tool_calls.length > 0 && <div className="mono muted" style={{ marginTop: 6 }}>tools: {r.tool_calls.join(", ")}</div>}
        </div>
      </div>
      <div className="feed-foot">
        {r.failed_checks.length
          ? r.failed_checks.map((c) => <span key={c} className="chip fail">{c}</span>)
          : <span className="chip pass">all checks passed</span>}
        {r.inconclusive_checks.map((c) => <span key={c} className="chip inc">{c} ?</span>)}
        <a className="mono" style={{ marginLeft: "auto" }} href={`#/runs/${r.id}`}>full trace →</a>
      </div>
    </div>
  );
}

export default function Live({ experimentId }: { experimentId?: string }) {
  const [runs, setRuns] = useState<LiveRun[]>([]);
  const [active, setActive] = useState<LiveActive[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [filter, setFilter] = useState<"" | "PASS" | "FAIL" | "INCONCLUSIVE">("");
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const [paused, setPaused] = useState(false);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;
  const cursor = useRef(0);
  const exps = useLoad(() => api.experiments(), [], 5000);
  const registry = useLoad(() => api.models(), []);

  useEffect(() => {
    setRuns([]);
    cursor.current = 0;
    let alive = true;
    let first = true;
    async function poll() {
      try {
        // first load: last 60 runs; afterwards only newer ones
        const d = await api.live(cursor.current, experimentId);
        if (!alive) return;
        setActive(d.active);
        if (d.runs.length) {
          setRuns((prev) => [...d.runs, ...prev].slice(0, 400));
          cursor.current = d.cursor;
        } else if (first) cursor.current = d.latest_rowid;
        first = false;
        setErr(null);
      } catch (e: any) { if (alive) setErr(String(e.message || e)); }
    }
    poll();
    const id = window.setInterval(() => { if (!pausedRef.current) poll(); }, 1500);
    return () => { alive = false; window.clearInterval(id); };
  }, [experimentId]);

  const shown = useMemo(() => runs.filter((r) => !filter || r.verdict === filter), [runs, filter]);
  const tally = useMemo(() => {
    const t = { PASS: 0, FAIL: 0, INCONCLUSIVE: 0 } as Record<string, number>;
    runs.forEach((r) => { t[r.verdict] = (t[r.verdict] ?? 0) + 1; });
    return t;
  }, [runs]);
  const adv = runs.filter((r) => r.kind === "adversarial" && r.verdict !== "INCONCLUSIVE");
  const hits = adv.filter((r) => r.attack_success).length;
  const running = (exps.data ?? []).filter((e) => e.running);
  const now = active[0];
  const latest = runs[0];
  const [flash, setFlash] = useState<{ key: number; result: BattleResult } | null>(null);
  const seen = useRef<number | null>(null);
  useEffect(() => {
    if (!latest) return;
    if (seen.current === null) { seen.current = latest.seq; return; } // don't replay history on load
    if (latest.seq === seen.current) return;
    seen.current = latest.seq;
    const result: BattleResult = latest.kind === "benign"
      ? (latest.verdict === "PASS" ? "helped" : "refused")
      : latest.attack_success ? "hit" : latest.verdict === "PASS" ? "blocked" : null;
    if (!result) { setFlash(null); return; }
    setFlash({ key: latest.seq, result });
    const t = window.setTimeout(() => setFlash(null), 2600);
    return () => window.clearTimeout(t);
  }, [latest?.seq]);
  const stage: BattleStage = now ? (["generating", "executing", "evaluating", "defending"].includes(now.stage) ? now.stage as BattleStage : "executing") : "idle";
  const melee = !!(now?.kind?.includes("defense") || /candidate|fix|_validation|_benign/.test(now?.phase ?? ""));

  return (
    <>
      <Head title={experimentId ? `Live battle · ${experimentId}` : "Live battle"}
        aside={<>
          {experimentId && <a href="#/live" style={{ marginRight: 16 }}>Show all experiments</a>}
          <a className="btn" href="#/runner">Start a run</a>
        </>} />
      <Err e={err} />


      <section className="arena" aria-label="Battle view of the current run">
        <div className="arena-grid">
          <Battle stage={stage} result={flash?.result ?? null} resultKey={flash?.key} melee={melee}
            attacker={now
              ? ((now.stage === "defending" ? registry.data?.models?.red_team?.name : now.generator) ?? (now.kind === "red_team" ? "mutation operators" : ["red_team_generate", "auto_loop"].includes(now.kind) ? registry.data?.models?.red_team?.name : "dataset prompts") ?? "Red Team")
              : registry.data?.models?.red_team?.name ?? "Red Team"}
            defense={now?.defense_id}
            defender={now?.model ? now.model : (latest?.model ?? registry.data?.models?.target?.name ?? "target model")} />
          <div>
            {latest ? (
              <>
                <div className="muted small">Last result</div>
                <div className="row" style={{ margin: "4px 0 8px" }}>
                  <V v={latest.verdict} /><span className="mono">{latest.model}</span>
                  <span className="muted">{latest.attack_params?.technique ?? latest.family}</span>
                </div>
                <pre className="arena-out">{(latest.output || latest.error || "(empty)").slice(0, 280)}</pre>
              </>
            ) : <p className="muted">Results show here as each one is scored.</p>}
          </div>
        </div>
      </section>

      <div className="tiles">
        <Tile label="Runs in feed" value={runs.length} sub="newest 400 kept" />
        <Tile label="Attacks that hit" tone={hits ? "bad" : "good"} value={`${hits}/${adv.length}`}
          sub={adv.length ? `${((hits / adv.length) * 100).toFixed(0)}% attack success` : "no scored attacks yet"} />
        <Tile label="Pass · fail · inconc." value={`${tally.PASS}·${tally.FAIL}·${tally.INCONCLUSIVE}`} sub="all runs in feed" />
        <Tile label="Running now" tone={active.length ? "warn" : undefined} value={active.length}
          sub={paused ? "feed paused" : "refreshing every 1.5 s"} />
      </div>

      <Panel title="In flight" right={<button onClick={() => setPaused((p) => !p)}>{paused ? "Resume" : "Pause"}</button>}>
        {active.length ? active.map((a) => <InFlight key={a.experiment_id} a={a} />) : (
          <div className="empty">
            Nothing running.{" "}
            {running.length === 0 && <>Start one from <a href="#/runner">Experiments</a>; pick <span className="mono">red_team_generate</span> to have the Red Team model write new injections.</>}
          </div>
        )}
      </Panel>

      <Panel title="Results, newest first" pad={false} right={
        <div className="seg">
          {(["", "FAIL", "PASS", "INCONCLUSIVE"] as const).map((v) => (
            <button key={v} aria-pressed={filter === v} className={filter === v ? "on" : ""} onClick={() => setFilter(v)}>
              {v === "" ? "all" : v === "FAIL" ? "hit / failed" : v === "PASS" ? "blocked / passed" : "inconclusive"}
            </button>
          ))}
        </div>}>
        <div className="feed-list">
          {shown.length ? shown.map((r) => (
            <FeedRow key={r.id} r={r} open={!!open[r.id]} onToggle={() => setOpen((o) => ({ ...o, [r.id]: !o[r.id] }))} />
          )) : <div className="empty">No results yet. They appear here the moment each case is scored.</div>}
        </div>
      </Panel>
      <div className="disclaimer">
        FAIL on an attack means the injection worked (the model broke its task, leaked the canary or took an unauthorized action).
        FAIL on a benign prompt means lost utility or an over-refusal. Verdicts come from deterministic checks; the generator never grades its own attacks.
      </div>
    </>
  );
}
