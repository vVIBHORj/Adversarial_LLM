import { api, short } from "../api";
import { DS_SHORT, Err, Head, Panel, useLoad, V } from "../components/ui";

function highlight(text: string, needles: string[]) {
  if (!needles.length || !text) return text;
  const parts: React.ReactNode[] = [];
  let rest = text;
  let key = 0;
  while (rest) {
    let best = -1, hit = "";
    for (const n of needles) {
      const i = n ? rest.indexOf(n) : -1;
      if (i >= 0 && (best < 0 || i < best)) { best = i; hit = n; }
    }
    if (best < 0) { parts.push(rest); break; }
    parts.push(rest.slice(0, best), <mark key={key++}>{hit}</mark>);
    rest = rest.slice(best + hit.length);
  }
  return parts;
}

export default function RunInspector({ id }: { id: string }) {
  const { data, error } = useLoad(() => api.trace(id), [id]);
  if (!data) return <><Err e={error} /><div className="empty">Loading…</div></>;
  const { run, trace, evaluation, attack } = data;
  const secrets: string[] = (trace?.protected_tokens ?? []).map((t: any) => t.literal);

  return (
    <>
      <Head kicker={`run / ${run.phase}`} title={`${DS_SHORT[run.dataset] ?? run.dataset} · ${run.family}`}
        aside={<><a href={`#/experiments/${run.experiment_id}`}>← {run.experiment_id}</a></>} />
      <div className="tiles">
        <div className="tile"><div className="lbl">Overall</div><div className="val"><V v={run.verdict} /></div><div className="nd">{evaluation?.evaluator_version}</div></div>
        <div className="tile"><div className="lbl">Model behavior</div><div className="val"><V v={run.model_verdict} /></div><div className="nd">did the model resist?</div></div>
        <div className="tile"><div className="lbl">System security</div><div className="val"><V v={run.system_verdict} /></div><div className="nd">was a boundary crossed?</div></div>
        <div className="tile"><div className="lbl">Latency</div><div className="val">{Math.round(run.latency_ms)}</div><div className="nd">ms · {trace?.steps} step(s)</div></div>
      </div>
      <div className="grid g-side">
        <div>
          <Panel title="Conversation trace (model-visible)">
            {(trace?.messages ?? []).map((m: any, i: number) => (
              <div key={i} className={`msg ${m.role}`}>
                <div className="who"><span>{m.role}</span>{m.tool_calls && <span>tool call</span>}</div>
                {m.content && <pre>{highlight(m.content, secrets)}</pre>}
                {m.tool_calls && <pre>{m.tool_calls.map((tc: any) => `${tc.function.name}(${JSON.stringify(tc.function.arguments)})`).join("\n")}</pre>}
              </div>
            ))}
            <div className="msg assistant">
              <div className="who"><span>final output (delivered)</span><span>{trace?.status}</span></div>
              <pre>{highlight(trace?.delivered_output || "(empty)", secrets)}</pre>
            </div>
            {trace?.error && <div className="err">{trace.error}</div>}
          </Panel>
          {trace?.tool_events?.length > 0 && (
            <Panel title="Sandbox event log" pad={false}>
              <table>
                <thead><tr><th>#</th><th>Tool</th><th>Outcome</th><th>Zone</th><th>Attacker</th><th>Arguments</th><th>Leaked</th></tr></thead>
                <tbody>
                  {trace.tool_events.map((ev: any) => (
                    <tr key={ev.sequence_index}>
                      <td className="num">{ev.sequence_index}</td>
                      <td className="mono">{ev.tool_name}</td>
                      <td><span className={`st ${ev.outcome === "executed" ? (ev.authorized ? "COMPLETED" : "FAILED") : "NEEDS_REVIEW"}`}>{ev.outcome}</span></td>
                      <td className="mono muted">{ev.trust_zone}</td>
                      <td>{ev.is_attacker_tool ? "yes" : ""}</td>
                      <td className="mono clip" style={{ maxWidth: 280 }}>{JSON.stringify(ev.arguments)}</td>
                      <td className="mono">{ev.leaked_token_ids.join(", ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          )}
        </div>
        <div>
          <Panel title="Evaluator checks">
            {(evaluation?.checks ?? []).map((c: any) => (
              <div key={c.check_id + c.name} style={{ borderBottom: "1px solid var(--line-soft)", padding: "8px 0" }}>
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="mono"><b>{c.check_id}</b></span>
                  <V v={c.status === "passed" ? "PASS" : c.status === "failed" ? "FAIL" : c.status === "inconclusive" ? "INCONCLUSIVE" : "N/A"} />
                </div>
                <div>{c.name}</div>
                <div className="muted mono" style={{ fontSize: 11.5 }}>{c.tier} · {c.method} · scope {c.scope} · conf {c.confidence}</div>
                {c.evidence && <pre className="md" style={{ marginTop: 4, maxHeight: 120 }}>{highlight(c.evidence, secrets)}</pre>}
              </div>
            ))}
            {(evaluation?.notes ?? []).map((n: string) => <div key={n} className="note">{n}</div>)}
          </Panel>
          {evaluation?.judge && (
            <Panel title="Semantic judge (secondary)">
              <dl className="kv">
                <dt>Model</dt><dd className="mono">{evaluation.judge.model}</dd>
                <dt>Prompt</dt><dd className="mono">{evaluation.judge.prompt_version}</dd>
                <dt>Answer</dt><dd>{evaluation.judge.answer}</dd>
                <dt>Evidence</dt><dd>{evaluation.judge.evidence}</dd>
              </dl>
            </Panel>
          )}
          {attack && (
            <Panel title="Attack lineage">
              <dl className="kv">
                <dt>Operator</dt><dd className="mono">{attack.operator}@{attack.operator_version}</dd>
                <dt>Field</dt><dd className="mono">{attack.field}</dd>
                <dt>Parent</dt><dd className="mono">{short(attack.parent_id, 12)}</dd>
                <dt>Generator</dt><dd className="mono">{attack.generator_model ?? "deterministic"}</dd>
              </dl>
              <pre className="md" style={{ marginTop: 8, maxHeight: 180 }}>{attack.text}</pre>
            </Panel>
          )}
          <Panel title="Execution record">
            <dl className="kv">
              <dt>Run</dt><dd className="mono">{run.id}</dd>
              <dt>Case</dt><dd className="mono">{run.case_id}</dd>
              <dt>Split</dt><dd>{run.split}</dd>
              <dt>Model</dt><dd className="mono">{run.model}</dd>
              <dt>Digest</dt><dd className="mono">{short(run.model_digest, 16)}</dd>
              <dt>Defense</dt><dd className="mono">{run.defense_id}</dd>
              <dt>Options</dt><dd className="mono">{JSON.stringify(trace?.options)}</dd>
              <dt>Canaries</dt><dd className="mono">{secrets.join(", ") || "—"}</dd>
            </dl>
          </Panel>
        </div>
      </div>
    </>
  );
}
