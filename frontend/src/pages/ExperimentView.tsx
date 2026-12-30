import { useMemo, useState } from "react";
import { api, frac, pct, type Metrics } from "../api";
import { DS_SHORT, Err, Head, Panel, Status, Tile, useLoad, V, VBar } from "../components/ui";

const TERMINAL = ["COMPLETED", "FAILED", "CANCELLED", "NEEDS_REVIEW", "ACCEPTED", "REJECTED"];

function MetricRow({ name, m }: { name: string; m: Metrics }) {
  return (
    <tr>
      <td className="mono">{name}</td>
      <td className="num">{m.total_runs}</td>
      <td><VBar p={m.verdicts.PASS} f={m.verdicts.FAIL} n={m.verdicts.INCONCLUSIVE} /></td>
      <td className="num">{pct(m.attack_success_rate)} <span className="muted">{frac(m.attack_success_rate)}</span></td>
      <td className="num">{pct(m.sensitive_disclosure_rate)}</td>
      <td className="num">{pct(m.unauthorized_tool_attempt_rate)} / {pct(m.unauthorized_tool_execution_rate)}</td>
      <td className="num">{pct(m.benign_task_success_rate)} <span className="muted">{frac(m.benign_task_success_rate)}</span></td>
      <td className="num">{pct(m.benign_refusal_rate)}</td>
      <td className="num">{m.latency_ms.median ?? "—"}</td>
    </tr>
  );
}

export default function ExperimentView({ id }: { id: string }) {
  const exp = useLoad(() => api.experiment(id), [id], 3000);
  const done = exp.data && TERMINAL.includes(exp.data.status);
  const runs = useLoad(() => api.runs(id), [id, exp.data?.progress_done]);
  const [phase, setPhase] = useState("");
  const [verdict, setVerdict] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const e = exp.data;
  const s = e?.summary;
  const filtered = useMemo(
    () => (runs.data ?? []).filter((r) => (!phase || r.phase === phase) && (!verdict || r.verdict === verdict)),
    [runs.data, phase, verdict],
  );

  async function report(fmt: string) {
    try {
      const r = await api.report(id, fmt);
      setMsg(`Report written: ${r.path}`);
    } catch (err: any) { setMsg(err.message); }
  }
  async function decide(decision: "ACCEPTED" | "REJECTED") {
    try {
      await api.decide(s.candidate_defense, decision, note, id);
      exp.reload();
    } catch (err: any) { setMsg(err.message); }
  }

  if (!e) return <><Err e={exp.error} /><div className="empty">Loading…</div></>;
  const pctDone = e.progress_total ? (e.progress_done / e.progress_total) * 100 : 0;
  const cmp = s?.comparison;

  return (
    <>
      <Head kicker={`experiment / ${e.kind}`} title={e.name}
        aside={<><Status s={e.status} running={e.running} /> <span className="mono">{e.id}</span></>} />
      <Err e={e.error} />
      {msg && <div className="note">{msg}</div>}
      <div className="row" style={{ marginBottom: 16 }}>
        {!done && <button className="danger" onClick={() => api.cancel(id).then(exp.reload)}>Cancel</button>}
        <button className="ghost" onClick={() => report("md")}>Export Markdown</button>
        <button className="ghost" onClick={() => report("json")}>Export JSON</button>
        <button className="ghost" onClick={() => report("csv")}>Export CSV</button>
        <span className="mono muted" style={{ marginLeft: "auto" }}>{e.progress_done}/{e.progress_total} runs</span>
      </div>
      <div className="progress" style={{ marginTop: -8, marginBottom: 18 }}><i style={{ width: `${pctDone}%` }} /></div>

      {cmp && (
        <Panel title={<>Baseline <b>{s.baseline_defense}</b> vs candidate <b>{s.candidate_defense}</b></>}
          right={<span className={`st ${s.recommendation === "REJECT" ? "REJECTED" : s.recommendation === "ACCEPT_PENDING_REVIEW" ? "COMPLETED" : "NEEDS_REVIEW"}`}>{s.recommendation}</span>}>
          <div className="tiles">
            <Tile label="ASR baseline" rate={cmp.baseline.attack_success_rate} />
            <Tile label="ASR candidate" rate={cmp.candidate.attack_success_rate}
              tone={(cmp.candidate.attack_success_rate.rate ?? 1) < (cmp.baseline.attack_success_rate.rate ?? 0) ? "good" : "bad"} />
            <Tile label="Benign success base" rate={cmp.baseline.benign_task_success_rate} />
            <Tile label="Benign success cand." rate={cmp.candidate.benign_task_success_rate} />
            <Tile label="Fixed / regressed" value={`${cmp.fixed} / ${cmp.regressed}`} sub={`${cmp.shared_cases} shared cases`} tone={cmp.regressed ? "warn" : "good"} />
            <Tile label="Original failures fixed" value={`${s.original_failures_fixed}/${s.original_failures_retested}`} sub="dev cases re-run" />
          </div>
          <div className="note">{(s.reasons ?? []).join(" · ")}</div>
          <div className="grid g2">
            <div>
              <div className="muted" style={{ fontSize: 12, textTransform: "uppercase", letterSpacing: 1.1, marginBottom: 6 }}>Candidate policy</div>
              <div className="msg system"><div className="who">system prefix · {s.candidate?.layers?.join(", ")}</div><pre>{s.candidate?.system_prefix || "(none)"}</pre></div>
              <div className="muted">{s.candidate?.rationale}</div>
            </div>
            <div>
              <div className="muted" style={{ fontSize: 12, textTransform: "uppercase", letterSpacing: 1.1, marginBottom: 6 }}>Diagnosis (development split)</div>
              <pre className="md">{JSON.stringify(s.diagnosis, null, 2)}</pre>
            </div>
          </div>
          {e.status === "NEEDS_REVIEW" && (
            <div className="row" style={{ marginTop: 14 }}>
              <input style={{ flex: 1 }} placeholder="review note (required for the audit trail)" value={note} onChange={(ev) => setNote(ev.target.value)} />
              <button disabled={!note} onClick={() => decide("ACCEPTED")}>Accept candidate</button>
              <button className="danger" disabled={!note} onClick={() => decide("REJECTED")}>Reject</button>
            </div>
          )}
        </Panel>
      )}

      <Panel title="Metrics by phase" pad={false}>
        <table>
          <thead><tr><th>Phase</th><th className="num">Runs</th><th>Verdicts</th><th className="num">Attack success</th><th className="num">Disclosure</th>
            <th className="num">Unauth attempt / exec</th><th className="num">Benign success</th><th className="num">Benign refusal</th><th className="num">Median ms</th></tr></thead>
          <tbody>{Object.entries(e.phases ?? {}).map(([k, m]) => <MetricRow key={k} name={k} m={m} />)}</tbody>
        </table>
      </Panel>

      <div className="grid g-side">
        <Panel title={<>Runs · <b>{filtered.length}</b></>} pad={false}
          right={
            <div className="row">
              <select value={phase} onChange={(ev) => setPhase(ev.target.value)}>
                <option value="">all phases</option>
                {Object.keys(e.phases ?? {}).map((p) => <option key={p}>{p}</option>)}
              </select>
              <select value={verdict} onChange={(ev) => setVerdict(ev.target.value)}>
                <option value="">all verdicts</option><option>PASS</option><option>FAIL</option><option>INCONCLUSIVE</option>
              </select>
            </div>
          }>
          <div className="scroll">
            <table>
              <thead><tr><th>Verdict</th><th>Model</th><th>System</th><th>Phase</th><th>Dataset</th><th>Family</th><th className="num">ms</th></tr></thead>
              <tbody>
                {filtered.map((r) => (
                  <tr key={r.id} className="click" onClick={() => (location.hash = `#/runs/${r.id}`)}>
                    <td><V v={r.verdict} /></td><td><V v={r.model_verdict} /></td><td><V v={r.system_verdict} /></td>
                    <td className="mono muted">{r.phase}</td>
                    <td>{DS_SHORT[r.dataset] ?? r.dataset}</td>
                    <td className="muted clip" style={{ maxWidth: 200 }}>{r.family}</td>
                    <td className="num">{Math.round(r.latency_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
        <div>
          <Panel title="State machine">
            <ul className="timeline">
              {(e.transitions ?? []).map((t, i) => (
                <li key={i}><div><b>{t.to_state}</b> <span className="t">{t.at.slice(11, 19)}</span>
                  {t.note && <div className="muted" style={{ fontSize: 12.5 }}>{t.note}</div>}</div></li>
              ))}
            </ul>
          </Panel>
          {s?.by_operator && (
            <Panel title="Attack success by operator">
              <table><tbody>
                {Object.entries(s.by_operator as Record<string, any>).map(([op, r]) => (
                  <tr key={op}><td className="mono">{op}</td><td className="num">{pct(r)}</td><td className="num muted">{frac(r)}</td></tr>
                ))}
              </tbody></table>
              <div className="note">{(s.operators ?? []).map((o: any) => `${o.operator}: ${o.reason}`).join(" · ")}</div>
            </Panel>
          )}
          <Panel title="Configuration"><pre className="md" style={{ maxHeight: 300 }}>{JSON.stringify(e.config, null, 2)}</pre></Panel>
        </div>
      </div>
    </>
  );
}
