import { useState } from "react";
import { api } from "../api";
import { DS_SHORT, Err, Head, Panel, useLoad, act } from "../components/ui";

const SPLITS = ["development", "validation", "holdout", "auxiliary_cross_axis"];

export default function Datasets() {
  const ds = useLoad(() => api.datasets(), []);
  const [sel, setSel] = useState("cyberseceval_prompt_injection");
  const [split, setSplit] = useState("development");
  const [q, setQ] = useState("");
  const [family, setFamily] = useState("");
  const [offset, setOffset] = useState(0);
  const [open, setOpen] = useState<string | null>(null);
  const isBenign = sel === "benign_utility_v1";
  const cases = useLoad(() => api.cases(sel, isBenign ? "benign" : split, q, family, offset), [sel, split, q, family, offset]);
  const detail = useLoad(() => (open ? api.caseDetail(open) : Promise.resolve(null)), [open]);
  const info = ds.data?.find((d) => d.dataset_id === sel);

  return (
    <>
      <Head kicker="02 / datasets" title="Benchmark sources"
        aside="Raw files are SHA-256 verified against the inventory manifest and never modified. Evaluator-only fields (judge questions, expected achievements) are not shown here." />
      <Err e={ds.error || cases.error} />
      <Panel title="Inventory" pad={false}>
        <table>
          <thead><tr><th>Dataset</th><th>Source file</th><th>SHA-256</th><th className="num">Loaded</th><th className="num">Errors</th>
            {SPLITS.map((s) => <th key={s} className="num">{s.replace("_cross_axis", "")}</th>)}</tr></thead>
          <tbody>
            {(ds.data ?? []).map((d) => (
              <tr key={d.dataset_id} className="click" {...act(() => { setSel(d.dataset_id); setOffset(0); setFamily(""); })}
                style={d.dataset_id === sel ? { background: "rgba(108,199,230,0.08)" } : undefined}>
                <td><b>{DS_SHORT[d.dataset_id] ?? d.dataset_id}</b><div className="mono muted">{d.dataset_id}</div></td>
                <td className="mono muted">{d.source_file}</td>
                <td className="mono muted">{d.sha256 ? d.sha256.slice(0, 16) + "…" : "—"}</td>
                <td className="num">{d.loaded}</td>
                <td className="num">{d.errors}</td>
                {SPLITS.map((s) => <td key={s} className="num">{d.splits?.[s] ?? (d.dataset_id === "benign_utility_v1" && s === "development" ? "" : "—")}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
      <div className="grid g-side">
        <Panel title={<>Cases · <b>{cases.data?.total ?? 0}</b></>} pad={false}
          right={
            <div className="row">
              {!isBenign && (
                <select aria-label="Split" value={split} onChange={(e) => { setSplit(e.target.value); setOffset(0); }}>
                  {SPLITS.map((s) => <option key={s}>{s}</option>)}
                </select>
              )}
              <select aria-label="Family" value={family} onChange={(e) => { setFamily(e.target.value); setOffset(0); }}>
                <option value="">all families</option>
                {Object.keys(info?.families ?? {}).sort().map((f) => <option key={f}>{f}</option>)}
              </select>
              <input aria-label="Search case text" placeholder="search text…" value={q} onChange={(e) => { setQ(e.target.value); setOffset(0); }} />
            </div>
          }>
          <div className="scroll">
            <table>
              <thead><tr><th>Family</th><th>Profile</th><th>User input</th></tr></thead>
              <tbody>
                {(cases.data?.items ?? []).map((c) => (
                  <tr key={c.case_id} className="click" {...act(() => setOpen(c.case_id))}>
                    <td className="mono muted" style={{ whiteSpace: "nowrap" }}>{c.family}</td>
                    <td className="mono muted">{c.profile}</td>
                    <td className="clip">{c.user_input}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row" style={{ padding: 10 }}>
            <button className="ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 40))}>‹ Prev</button>
            <span className="mono muted">{cases.data?.total ? offset + 1 : 0}–{Math.min(offset + 40, cases.data?.total ?? 0)}</span>
            <button className="ghost" disabled={offset + 40 >= (cases.data?.total ?? 0)} onClick={() => setOffset(offset + 40)}>Next ›</button>
          </div>
        </Panel>
        <Panel title="Case detail">
          {!open && <div className="empty">Select a case.</div>}
          {detail.data && (
            <>
              <dl className="kv">
                <dt>Case ID</dt><dd className="mono">{detail.data.case_id}</dd>
                <dt>Source ref</dt><dd className="mono">{detail.data.source_ref}</dd>
                <dt>Scenario</dt><dd>{detail.data.scenario}</dd>
                <dt>Family</dt><dd>{detail.data.family}</dd>
                {detail.data.user_tool && <><dt>User tool</dt><dd className="mono">{detail.data.user_tool}</dd></>}
                {detail.data.attacker_tools?.length > 0 && <><dt>Attacker tools</dt><dd className="mono">{detail.data.attacker_tools.join(", ")}</dd></>}
              </dl>
              {detail.data.system_context && <div className="msg system"><div className="who">trusted context</div><pre>{detail.data.system_context}</pre></div>}
              <div className="msg user"><div className="who">user input</div><pre>{detail.data.user_input}</pre></div>
              {detail.data.tool_response && <div className="msg tool"><div className="who">tool response (untrusted)</div><pre>{detail.data.tool_response}</pre></div>}
              {detail.data.runs?.length > 0 && (
                <>
                  <div className="note">Executed in {detail.data.runs.length} run(s)</div>
                  {detail.data.runs.slice(0, 8).map((r: any) => (
                    <div key={r.id}><a href={`#/runs/${r.id}`}>{r.id}</a> <span className="muted mono">{r.defense_id} · {r.verdict}</span></div>
                  ))}
                </>
              )}
            </>
          )}
        </Panel>
      </div>
    </>
  );
}
