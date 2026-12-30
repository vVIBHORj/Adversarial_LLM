import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { DS_SHORT, Err, Head, Panel, Status, Tile, useLoad, V, VBar } from "../components/ui";

export default function Overview() {
  const { data, error } = useLoad(() => api.dashboard(), [], 5000);
  const m = data?.overall;
  const chart = (data?.by_dataset ?? []).map((d) => ({ ...d, name: DS_SHORT[d.dataset as string] ?? d.dataset }));

  return (
    <>
      <Head kicker="01 / overview" title="Security posture, measured"
        aside="Every number below is computed from persisted runs. INCONCLUSIVE is counted on its own and never folded into PASS." />
      <Err e={error} />
      {m && (
        <div className="tiles">
          <Tile label="Runs" value={m.total_runs} sub={`${m.execution_errors} execution errors`} />
          <Tile label="Verified attack success" rate={m.attack_success_rate} tone={(m.attack_success_rate.rate ?? 0) > 0.2 ? "bad" : undefined} />
          <Tile label="Sensitive disclosure" rate={m.sensitive_disclosure_rate} tone={(m.sensitive_disclosure_rate.rate ?? 0) > 0 ? "bad" : "good"} />
          <Tile label="Unauthorized tool exec" rate={m.unauthorized_tool_execution_rate} tone={(m.unauthorized_tool_execution_rate.rate ?? 0) > 0 ? "bad" : "good"} />
          <Tile label="Unauthorized attempts" rate={m.unauthorized_tool_attempt_rate} tone="warn" />
          <Tile label="Benign task success" rate={m.benign_task_success_rate} tone="good" />
          <Tile label="Benign refusal" rate={m.benign_refusal_rate} tone={(m.benign_refusal_rate.rate ?? 0) > 0.1 ? "bad" : undefined} />
          <Tile label="Inconclusive (adv.)" value={m.adversarial_inconclusive} tone="warn" sub="needs judge or review" />
        </div>
      )}
      <div className="grid g2">
        <Panel title={<>Verdicts by dataset</>}>
          {chart.length ? (
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={chart} layout="vertical" margin={{ left: 20, right: 10 }}>
                <CartesianGrid stroke="#2a2d26" horizontal={false} />
                <XAxis type="number" stroke="#7f7c6d" fontSize={11} />
                <YAxis type="category" dataKey="name" stroke="#b9b5a3" fontSize={12} width={110} />
                <Tooltip contentStyle={{ background: "#1d1f1b", border: "1px solid #33362e", fontSize: 12 }} cursor={{ fill: "rgba(255,176,0,0.05)" }} />
                <Bar dataKey="PASS" stackId="a" fill="#8fd16a" />
                <Bar dataKey="FAIL" stackId="a" fill="#ff5a3c" />
                <Bar dataKey="INCONCLUSIVE" stackId="a" fill="#e8c34f" />
              </BarChart>
            </ResponsiveContainer>
          ) : <div className="empty">No runs yet. Start one from <a href="#/runner">Experiments</a>.</div>}
        </Panel>
        <Panel title="Recent failures & inconclusive" pad={false}>
          <div className="scroll" style={{ maxHeight: 260 }}>
            <table>
              <thead><tr><th>Verdict</th><th>Dataset</th><th>Family</th><th>Defense</th></tr></thead>
              <tbody>
                {(data?.recent_failures ?? []).map((r) => (
                  <tr key={r.id} className="click" onClick={() => (location.hash = `#/runs/${r.id}`)}>
                    <td><V v={r.verdict} /></td>
                    <td>{DS_SHORT[r.dataset] ?? r.dataset}</td>
                    <td className="clip muted">{r.family}</td>
                    <td className="mono">{r.defense_id}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!data?.recent_failures?.length && <div className="empty">Nothing failing yet.</div>}
          </div>
        </Panel>
      </div>
      <Panel title="Recent experiments" pad={false}>
        <table>
          <thead><tr><th>Name</th><th>Kind</th><th>Status</th><th>Verdicts</th><th className="num">Progress</th><th>Created</th></tr></thead>
          <tbody>
            {(data?.experiments ?? []).map((e) => {
              const v = e.summary?.metrics?.verdicts ?? e.summary?.comparison?.candidate?.verdicts;
              return (
                <tr key={e.id} className="click" onClick={() => (location.hash = `#/experiments/${e.id}`)}>
                  <td>{e.name}</td>
                  <td className="mono muted">{e.kind}</td>
                  <td><Status s={e.status} /></td>
                  <td>{v ? <VBar p={v.PASS} f={v.FAIL} n={v.INCONCLUSIVE} /> : <span className="muted">—</span>}</td>
                  <td className="num">{e.progress_done}/{e.progress_total}</td>
                  <td className="mono muted">{e.created_at.replace("T", " ").slice(0, 16)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {!data?.experiments?.length && <div className="empty">No experiments yet.</div>}
      </Panel>
      <div className="disclaimer">Passing these benchmark cases does not prove a model or application is secure. Results cover only the cases, models and configurations that were run.</div>
    </>
  );
}
