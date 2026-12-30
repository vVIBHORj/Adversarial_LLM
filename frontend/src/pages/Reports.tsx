import { useState } from "react";
import { api } from "../api";
import { Err, Head, Panel, useLoad, act } from "../components/ui";

export default function Reports() {
  const reports = useLoad(() => api.reports(), []);
  const attacks = useLoad(() => api.attacks(), []);
  const [open, setOpen] = useState<string | null>(null);
  const text = useLoad(() => (open ? api.reportText(open) : Promise.resolve("")), [open]);

  return (
    <>
      <Head kicker="05 / reports" title="Reproducible reports"
        aside="Reports are written to ./reports. Generate them from an experiment page; Markdown previews here, JSON and CSV download." />
      <Err e={reports.error || text.error || attacks.error} />
      <div className="grid g-side">
        <Panel title="Preview">
          {!open && <div className="empty">Select a report.</div>}
          {open && <pre className="md">{text.data}</pre>}
        </Panel>
        <div>
          <Panel title="Generated reports" pad={false}>
            <table>
              <thead><tr><th>Experiment</th><th>Format</th><th>Created</th></tr></thead>
              <tbody>
                {(reports.data ?? []).map((r) => (
                  <tr key={r.id} className="click" {...act(() => (r.format === "md" ? setOpen(r.id) : window.open(`/api/reports/${r.id}`)))}>
                    <td className="mono">{r.experiment_id}</td>
                    <td className="mono">{r.format}</td>
                    <td className="mono muted">{r.created_at.replace("T", " ").slice(0, 16)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!reports.data?.length && <div className="empty">No reports yet.</div>}
          </Panel>
          <Panel title="Red Team operator history" pad={false}>
            <table>
              <thead><tr><th>Operator</th><th className="num">Runs</th><th className="num">Verified successes</th><th className="num">Inconcl.</th></tr></thead>
              <tbody>
                {(attacks.data?.operator_stats ?? []).map((o) => (
                  <tr key={o.operator}><td className="mono">{o.operator}</td><td className="num">{o.runs}</td>
                    <td className="num">{o.successes}</td><td className="num">{o.inconclusive}</td></tr>
                ))}
              </tbody>
            </table>
            {!attacks.data?.operator_stats?.length && <div className="empty">No red team runs yet.</div>}
          </Panel>
        </div>
      </div>
    </>
  );
}
