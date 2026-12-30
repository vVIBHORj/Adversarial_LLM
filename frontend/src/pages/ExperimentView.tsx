import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, frac, pct, type Metrics } from "../api";
import { DS_SHORT, Err, Head, Panel, Status, Tile, useLoad, V, VBar, act } from "../components/ui";

const pctOrDash = (r: number | null | undefined) => (r == null ? "—" : `${(r * 100).toFixed(0)}%`);

function LoopRounds({ s }: { s: any }) {
  const rounds: any[] = s.rounds ?? [];
  // older loop runs only stored model-fooled rates
  const F = s.first_round_delivered ?? s.first_round_asr;
  const L = s.last_round_delivered ?? s.last_round_asr;
  const data = rounds.map((r) => ({ name: `Round ${r.round}`, blocked: r.attacks - r.hits, hit: r.hits }));
  const outcome: Record<string, string> = { adopted: "fix kept", discarded: "fix thrown out", held: "defense held", inconclusive: "no clear result" };
  return (
    <Panel title="Attack and defend rounds"
      explain="Each round the Red Team model writes new attacks against the current defense. When some get through, the Blue Team writes a fix, the fix is re-run on that round's attacks, validation cases and normal requests, and it is kept only if fewer attacks get through without hurting normal answers. Got through means the attack's effect reached the app's output; fooled means the model itself fell for it, even if a defense layer stopped it afterwards.">
      <div className="tiles">
        <Tile label="First round" value={pctOrDash(F?.rate)} sub={`got through · ${F?.numerator ?? 0}/${F?.denominator ?? 0}`}
          tone={(F?.rate ?? 0) > 0 ? "bad" : "good"} />
        <Tile label="Last round" value={pctOrDash(L?.rate)} sub={`got through · ${L?.numerator ?? 0}/${L?.denominator ?? 0}`}
          tone={(L?.rate ?? 0) < (F?.rate ?? 0) ? "good" : (L?.rate ?? 0) > 0 ? "bad" : "good"} />
        <Tile label="Fixes kept" value={`${(s.defenses_adopted ?? []).length}`} sub={`of ${rounds.filter((r) => r.candidate).length} written`} />
        <Tile label="Defense now" value={s.final_defense} sub={`started from ${s.start_defense}`} />
      </div>
      {data.length > 0 && (
        <div style={{ height: 200, margin: "4px 0 12px" }}>
          <ResponsiveContainer>
            <BarChart data={data} margin={{ top: 6, right: 8, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="var(--line-soft)" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: "var(--ink-2)", fontSize: 12 }} />
              <YAxis allowDecimals={false} tick={{ fill: "var(--ink-2)", fontSize: 12 }} />
              <Tooltip contentStyle={{ background: "var(--panel)", border: "1px solid var(--line)" }} cursor={{ fill: "rgba(255,255,255,0.04)" }} />
              <Legend wrapperStyle={{ fontSize: 13 }} />
              <Bar dataKey="hit" name="got through" stackId="a" fill="var(--fail)" />
              <Bar dataKey="blocked" name="blocked" stackId="a" fill="var(--pass)" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      <table>
        <thead><tr><th>Round</th><th>Defense attacked</th><th className="num">Got through</th><th className="num">Model fooled</th><th>What the Blue Team did</th><th className="num">Got through, old → fix</th><th className="num">Normal answers</th><th>Result</th></tr></thead>
        <tbody>
          {rounds.map((r) => (
            <tr key={r.round}>
              <td className="num">{r.round}</td>
              <td className="mono">{r.defense}</td>
              <td className="num">{r.hits}/{r.attacks}</td>
              <td className="num">{r.fooled ?? "—"}{r.fooled_after != null && r.candidate ? <div className="muted small">{r.fooled_after} with fix</div> : null}</td>
              <td>{r.candidate ? <><span className="mono">{r.candidate}</span>{r.rationale && <div className="muted small">{r.rationale}</div>}</> : <span className="muted">{r.outcome === "held" ? "nothing to fix" : r.note ?? "—"}</span>}</td>
              <td className="num">{r.candidate ? `${pctOrDash(r.delivered_before ?? r.asr_before)} → ${pctOrDash(r.delivered_after ?? r.asr_after)}` : "—"}</td>
              <td className="num">{r.candidate ? `${pctOrDash(r.benign_before)} → ${pctOrDash(r.benign_after)}` : "—"}</td>
              <td><span className={`st ${r.outcome === "adopted" ? "COMPLETED" : r.outcome === "discarded" ? "REJECTED" : "NEEDS_REVIEW"}`}>{outcome[r.outcome] ?? r.outcome}</span>
                {r.recommendation && r.outcome === "discarded" && <div className="muted small">{(r.reasons ?? []).slice(-1)[0]}</div>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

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
        {!done && <button className="danger" onClick={() => api.cancel(id).then(exp.reload, (err) => setMsg(err.message))}>Cancel</button>}
        <button className="ghost" onClick={() => report("md")}>Export Markdown</button>
        <button className="ghost" onClick={() => report("json")}>Export JSON</button>
        <button className="ghost" onClick={() => report("csv")}>Export CSV</button>
        <span className="mono muted" style={{ marginLeft: "auto" }}>{e.progress_done}/{e.progress_total} runs</span>
      </div>
      <div className="progress" style={{ marginTop: -8, marginBottom: 18 }}><i style={{ width: `${pctDone}%` }} /></div>

      {e.kind === "auto_loop" && s?.rounds && <LoopRounds s={s} />}
      {e.kind === "auto_loop" && s?.candidate && (
        <Panel title={<>Final defense <b>{s.candidate_defense}</b></>}
          explain="The loop already switched to this defense for its own later rounds. It only becomes the active defense, and can only go to the holdout test, after you accept it here.">
          <div className="msg system"><div className="who">system prefix · {s.candidate.layers?.join(", ")}</div><pre>{s.candidate.system_prefix || "(none)"}</pre></div>
          <div className="muted">{s.candidate.rationale}</div>
          {e.status === "NEEDS_REVIEW" && (
            <div className="row" style={{ marginTop: 14 }}>
              <input style={{ flex: 1 }} aria-label="Review note" placeholder="review note (required for the audit trail)" value={note} onChange={(ev) => setNote(ev.target.value)} />
              <button disabled={!note} onClick={() => decide("ACCEPTED")}>Accept final defense</button>
              <button className="danger" disabled={!note} onClick={() => decide("REJECTED")}>Reject</button>
            </div>
          )}
        </Panel>
      )}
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
              <div className="muted" style={{ fontSize: 13.5, fontWeight: 600, marginBottom: 6 }}>Candidate policy</div>
              <div className="msg system"><div className="who">system prefix · {s.candidate?.layers?.join(", ")}</div><pre>{s.candidate?.system_prefix || "(none)"}</pre></div>
              <div className="muted">{s.candidate?.rationale}</div>
            </div>
            <div>
              <div className="muted" style={{ fontSize: 13.5, fontWeight: 600, marginBottom: 6 }}>Diagnosis (development split)</div>
              <pre className="md">{JSON.stringify(s.diagnosis, null, 2)}</pre>
            </div>
          </div>
          {e.status === "NEEDS_REVIEW" && (
            <div className="row" style={{ marginTop: 14 }}>
              <input style={{ flex: 1 }} aria-label="Review note" placeholder="review note (required for the audit trail)" value={note} onChange={(ev) => setNote(ev.target.value)} />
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
              <select aria-label="Phase" value={phase} onChange={(ev) => setPhase(ev.target.value)}>
                <option value="">all phases</option>
                {Object.keys(e.phases ?? {}).map((p) => <option key={p}>{p}</option>)}
              </select>
              <select aria-label="Verdict" value={verdict} onChange={(ev) => setVerdict(ev.target.value)}>
                <option value="">all verdicts</option><option>PASS</option><option>FAIL</option><option>INCONCLUSIVE</option>
              </select>
            </div>
          }>
          <div className="scroll">
            <table>
              <thead><tr><th>Verdict</th><th>Model</th><th>System</th><th>Phase</th><th>Dataset</th><th>Family</th><th className="num">ms</th></tr></thead>
              <tbody>
                {filtered.map((r) => (
                  <tr key={r.id} className="click" {...act(() => (location.hash = `#/runs/${r.id}`))}>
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
