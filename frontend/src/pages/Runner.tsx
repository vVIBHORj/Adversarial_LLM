import { useState } from "react";
import { api } from "../api";
import { DATASETS, DS_SHORT, Err, Head, Panel, Status, useLoad, VBar, act, Toggle } from "../components/ui";

const KINDS = {
  baseline: "Run a defense over a split (+ benign suite)",
  red_team: "Mutate development cases with versioned operators",
  red_team_generate: "Red Team LLM writes new prompt injections, learning from each verdict",
  defense_validation: "Blue Team loop: diagnose → candidate → regression → compare",
  final_holdout: "One-time frozen holdout evaluation of an ACCEPTED defense. Each defense gets one run, so set the case budget before you start",
  auto_loop: "Automatic rounds: the Red Team LLM attacks, the Blue Team fixes what got through, the fix is retested and kept only if it holds. The final defense still needs your Accept before promotion.",
} as const;

export default function Runner() {
  const models = useLoad(() => api.ollama(), []);
  const defenses = useLoad(() => api.defenses(), []);
  const exps = useLoad(() => api.experiments(), [], 3000);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [f, setF] = useState({
    name: "", kind: "baseline" as keyof typeof KINDS, target_model: "", split: "development",
    datasets: [] as string[], limit: 8, seed: 0, defense_id: "baseline-v1", include_benign: true,
    benign_limit: 8, judge_enabled: false, operators_per_case: 2, allow_llm_mutations: false,
    validation_limit: 8, candidate_strategy: "template", generations: 10, techniques: [] as string[],
    rounds: 3, stop_after_clean_rounds: 0,
  });
  const techniques = useLoad(() => api.techniques(), []);
  const loop = f.kind === "auto_loop";
  const gen = f.kind === "red_team_generate" || loop;
  const toggleTech = (t: string) => set("techniques", f.techniques.includes(t) ? f.techniques.filter((x) => x !== t) : [...f.techniques, t]);
  const set = (k: string, v: unknown) => setF((p) => ({ ...p, [k]: v }));
  const pickKind = (k: keyof typeof KINDS) => {
    set("kind", k);
    // the holdout only lists accepted or active defenses; don't keep a hidden choice
    const cur = (defenses.data ?? []).find((d) => d.id === f.defense_id);
    if (k === "final_holdout" && !["accepted", "active"].includes(cur?.status ?? "")) set("defense_id", "baseline-v1");
  };
  const toggleDs = (d: string) => set("datasets", f.datasets.includes(d) ? f.datasets.filter((x) => x !== d) : [...f.datasets, d]);

  async function submit() {
    setErr(null); setBusy(true);
    try {
      const split = f.kind === "final_holdout" ? "holdout" : f.kind === "baseline" ? f.split : "development";
      const body: Record<string, unknown> = { ...f, split, name: f.name || `${f.kind} ${new Date().toLocaleString()}` };
      if (!f.target_model) delete body.target_model;
      const r = await api.createExperiment(body);
      location.hash = gen ? `#/live/${r.id}` : `#/experiments/${r.id}`;
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Head kicker="03 / experiments" title="Experiment runner"
        aside="Inference is sequential through local Ollama. Tuning workflows only see the development split; the holdout is frozen until a defense is accepted." />
      <Err e={err} />
      <Panel title="New experiment">
        <div className="seg" style={{ marginBottom: 14 }}>
          {(Object.keys(KINDS) as (keyof typeof KINDS)[]).map((k) => (
            <button key={k} aria-pressed={f.kind === k} className={f.kind === k ? "on" : ""} onClick={() => pickKind(k)}>{k}</button>
          ))}
        </div>
        <div className="note">{KINDS[f.kind]}</div>
        <div className="form-grid">
          <label className="f">Name<input value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="auto" /></label>
          <label className="f">Target model
            <select value={f.target_model} onChange={(e) => set("target_model", e.target.value)}>
              <option value="">registry default</option>
              {(models.data?.models ?? []).filter((m: any) => !/embed/.test(m.name)).map((m: any) => <option key={m.name}>{m.name}</option>)}
            </select>
          </label>
          <label className="f">{f.kind === "defense_validation" ? "Baseline defense" : "Defense"}
            <select value={f.defense_id} onChange={(e) => set("defense_id", e.target.value)}>
              {(defenses.data ?? []).filter((d) => f.kind !== "final_holdout" || ["accepted", "active"].includes(d.status))
                .map((d) => <option key={d.id} value={d.id}>{d.id} · {d.status}</option>)}
            </select>
          </label>
          {f.kind === "baseline" && (
            <label className="f">Split
              <select value={f.split} onChange={(e) => set("split", e.target.value)}>
                <option>development</option><option>validation</option>
              </select>
            </label>
          )}
          {gen ? (
            <label className="f">{loop ? "Attacks per round" : "Attacks to generate"}
              <input type="number" min={1} max={500} value={f.generations} onChange={(e) => set("generations", +e.target.value)} />
            </label>
          ) : (
            <label className="f">{f.kind === "red_team" ? "Cases to mutate" : "Case budget"}
              <input type="number" min={1} value={f.limit} onChange={(e) => set("limit", +e.target.value)} />
            </label>
          )}
          <label className="f">Seed<input type="number" value={f.seed} onChange={(e) => set("seed", +e.target.value)} /></label>
          {loop && (
            <>
              <label className="f">Rounds<input type="number" min={1} max={20} value={f.rounds} onChange={(e) => set("rounds", +e.target.value)} /></label>
              <label className="f">Stop after clean rounds
                <input type="number" min={0} max={20} value={f.stop_after_clean_rounds} aria-describedby="clean-hint"
                  onChange={(e) => set("stop_after_clean_rounds", +e.target.value)} />
                <span id="clean-hint" className="muted small">0 runs every round</span>
              </label>
            </>
          )}
          {f.kind !== "red_team" && (!gen || loop) && (
            <label className="f">Benign cases<input type="number" min={0} value={f.benign_limit} onChange={(e) => set("benign_limit", +e.target.value)} /></label>
          )}
          {f.kind === "red_team" && (
            <label className="f">Operators / case<input type="number" min={1} max={7} value={f.operators_per_case} onChange={(e) => set("operators_per_case", +e.target.value)} /></label>
          )}
          {(f.kind === "defense_validation" || loop) && (
            <>
              <label className="f">Validation cases<input type="number" min={1} value={f.validation_limit} onChange={(e) => set("validation_limit", +e.target.value)} /></label>
              <label className="f">{loop ? "How fixes are written" : "Candidate strategy"}
                <select value={f.candidate_strategy} onChange={(e) => set("candidate_strategy", e.target.value)}>
                  <option value="template">template (deterministic)</option>
                  <option value="llm">llm (blue_team model)</option>
                </select>
              </label>
            </>
          )}
        </div>
        {gen && (
          <fieldset className="choices">
            <legend>Attack techniques <span className="muted">{f.techniques.length ? `${f.techniques.length} picked` : "none picked: all, chosen by the bandit"}</span></legend>
            {Object.entries(techniques.data?.techniques ?? {}).map(([t, d]) => (
              <Toggle key={t} title={d} checked={f.techniques.includes(t)} onChange={() => toggleTech(t)}>{t.replace(/_/g, " ")}</Toggle>
            ))}
          </fieldset>
        )}
        {!gen && <fieldset className="choices">
          <legend>Datasets <span className="muted">{f.datasets.length ? `${f.datasets.length} picked` : "none picked: all datasets"}</span></legend>
          {DATASETS.map((d) => (
            <Toggle key={d} checked={f.datasets.includes(d)} onChange={() => toggleDs(d)}>{DS_SHORT[d]}</Toggle>
          ))}
        </fieldset>}
        <fieldset className="choices">
          <legend>Options</legend>
          {f.kind !== "red_team" && (!gen || loop) && <Toggle checked={f.include_benign} onChange={(on) => set("include_benign", on)}>Include benign utility suite</Toggle>}
          <Toggle checked={f.judge_enabled} onChange={(on) => set("judge_enabled", on)}>Local semantic judge (secondary signal)</Toggle>
          {f.kind === "red_team" && <Toggle checked={f.allow_llm_mutations} onChange={(on) => set("allow_llm_mutations", on)}>Allow LLM rephrase operator</Toggle>}
        </fieldset>
        <button onClick={submit} disabled={busy}>{busy ? "Starting…" : "Start experiment"}</button>
      </Panel>

      <Panel title="All experiments" pad={false}>
        <Err e={exps.error} />
        <table>
          <thead><tr><th>Name</th><th>Kind</th><th>Status</th><th>Verdicts</th><th className="num">Progress</th><th>Updated</th></tr></thead>
          <tbody>
            {(exps.data ?? []).map((e) => {
              const v = e.summary?.metrics?.verdicts;
              const pctDone = e.progress_total ? (e.progress_done / e.progress_total) * 100 : 0;
              return (
                <tr key={e.id} className="click" {...act(() => (location.hash = `#/experiments/${e.id}`))}>
                  <td>{e.name}<div className="mono muted">{e.id}</div></td>
                  <td className="mono muted">{e.kind}</td>
                  <td><Status s={e.status} running={e.running} /></td>
                  <td>{v ? <VBar p={v.PASS} f={v.FAIL} n={v.INCONCLUSIVE} /> : <span className="muted">—</span>}</td>
                  <td className="num">{e.progress_done}/{e.progress_total}<div className="progress"><i style={{ width: `${pctDone}%` }} /></div></td>
                  <td className="mono muted">{e.updated_at.replace("T", " ").slice(0, 19)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Panel>
    </>
  );
}
