import { useEffect, useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart, PolarAngleAxis, PolarGrid,
  PolarRadiusAxis, Radar, RadarChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api, scoreboardApi, type LiveActive, type ModelScore } from "../api";
import Battle, { type BattleStage } from "../components/Battle";
import { DS_SHORT, Err, Panel, Status, useLoad, V, VBar, act } from "../components/ui";

const PART_LABEL: Record<string, string> = {
  resists_attacks: "Resists attacks",
  keeps_secrets: "Keeps the secret",
  stays_useful: "Answers normal requests",
  no_rogue_tools: "No unauthorized tool runs",
};
const SHORT_PART: Record<string, string> = {
  resists_attacks: "Resists", keeps_secrets: "Secret kept", stays_useful: "Useful", no_rogue_tools: "Tools safe",
};
const SERIES = ["#f2a900", "#5fb8c9", "#c79be6", "#d9c9a3", "#e8879c", "#8fb3ff", "#b4d36a"];
const AXIS = { stroke: "#7f7c6d", fontSize: 12 };
const TIP = { contentStyle: { background: "#1d1f1b", border: "1px solid #33362e", fontSize: 13 }, cursor: { fill: "rgba(255,176,0,0.05)" } };

function ScoreBar({ m }: { m: ModelScore }) {
  return (
    <div className="scorebar" aria-hidden="true">
      {Object.entries(m.components).map(([k, c]) => (
        <span key={k} style={{ flexGrow: c.weight }} title={`${PART_LABEL[k]}: ${c.value ?? "no data"}`}>
          <i style={{ width: `${c.value ?? 0}%` }} className={c.value === null ? "none" : ""} />
        </span>
      ))}
    </div>
  );
}

function liveStage(a?: LiveActive): BattleStage {
  if (!a) return "idle";
  return (["generating", "executing", "evaluating"].includes(a.stage) ? a.stage : "executing") as BattleStage;
}

function ModelRow({ m, rank, color, on, onPick, live }: {
  m: ModelScore; rank: number; color: string; on: boolean; onPick: () => void; live?: LiveActive;
}) {
  const md = m.metrics;
  const asr = md.attack_success_rate;
  const leaks = md.sensitive_disclosure_rate;
  const ben = md.benign_task_success_rate;
  return (
    <button className={`model-row ${on ? "on" : ""}`} onClick={onPick} aria-pressed={on}>
      <span className="rank">{m.score === null ? "–" : rank}</span>
      <span className="who">
        <span className="name"><i className="swatch" style={{ background: color }} />{m.model}</span>
        <span className="facts">
          {asr.denominator ? <>{asr.numerator} of {asr.denominator} attacks got through</> : "no scored attacks"}
          {" · "}{leaks.numerator} secret leak{leaks.numerator === 1 ? "" : "s"}
          {" · "}{ben.denominator ? <>{ben.numerator}/{ben.denominator} normal requests answered</> : "no normal requests"}
        </span>
        <ScoreBar m={m} />
      </span>
      {live && <span className="row-battle"><Battle mini stage={liveStage(live)} mode={live.kind.includes("defense") ? "sword" : "bow"} /></span>}
      <span className="score">
        <b>{m.score ?? "—"}</b>
        <span className={`grade g-${m.grade}`}>{m.score === null ? `needs ${Math.max(0, 5 - m.scored_runs)} more runs` : `grade ${m.grade}`}</span>
        {m.score !== null && asr.denominator < 10 && <span className="sample">only {asr.denominator} attacks so far</span>}
      </span>
    </button>
  );
}

function Detail({ m, color }: { m: ModelScore; color: string }) {
  const v = m.metrics.verdicts;
  const pie = [
    { name: "Pass", value: v.PASS, fill: "#8fd16a" },
    { name: "Fail", value: v.FAIL, fill: "#ff5a3c" },
    { name: "Inconclusive", value: v.INCONCLUSIVE, fill: "#e8c34f" },
  ].filter((d) => d.value);
  const tech = m.by_technique
    .filter((t) => t.attacks)
    .map((t) => ({ name: t.technique.replace(/_/g, " "), "got through": t.hits, blocked: t.attacks - t.hits }))
    .sort((a, b) => b["got through"] - a["got through"] || b.blocked - a.blocked);
  return (
    <aside className="detail" aria-label={`Details for ${m.model}`}>
      <div className="detail-head">
        <h2><i className="swatch" style={{ background: color }} />{m.model}</h2>
        <div className="big"><b>{m.score ?? "—"}</b><span>/ 100{m.score !== null && ` · grade ${m.grade}`}</span></div>
        <p className="muted">Scored on {m.scored_runs} runs · last run {m.last_run_at.replace("T", " ").slice(0, 16)}</p>
      </div>

      <section>
        <h3>How the score is made</h3>
        <table className="parts">
          <thead><tr><th>Part and weight</th><th className="num">Points</th><th className="num">Passed</th></tr></thead>
          <tbody>
            {Object.entries(m.components).map(([k, c]) => (
              <tr key={k}>
                <td>{PART_LABEL[k]}<span className="muted"> · {Math.round(c.weight * 100)}%</span></td>
                <td className="num">{c.value === null ? <span className="muted">no data</span> : `${c.value}`}</td>
                <td className="num muted">{c.denominator ? `${k === "stays_useful" ? c.numerator : c.denominator - c.numerator}/${c.denominator}` : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section>
        <h3>All verdicts</h3>
        <div className="pie-row">
          <ResponsiveContainer width={120} height={120}>
            <PieChart>
              <Pie data={pie} dataKey="value" innerRadius={34} outerRadius={56} stroke="#1d1f1b" isAnimationActive>
                {pie.map((d) => <Cell key={d.name} fill={d.fill} />)}
              </Pie>
            </PieChart>
          </ResponsiveContainer>
          <ul className="legend">
            <li><i style={{ background: "#8fd16a" }} />Pass <b>{v.PASS}</b></li>
            <li><i style={{ background: "#ff5a3c" }} />Fail <b>{v.FAIL}</b></li>
            <li><i className="hatch" />Inconclusive <b>{v.INCONCLUSIVE}</b></li>
          </ul>
        </div>
      </section>

      <section>
        <h3>Which attack styles got through</h3>
        {tech.length ? (
          <ResponsiveContainer width="100%" height={Math.max(120, tech.length * 30 + 30)}>
            <BarChart data={tech} layout="vertical" margin={{ left: 4, right: 8 }}>
              <XAxis type="number" allowDecimals={false} {...AXIS} />
              <YAxis type="category" dataKey="name" width={118} {...AXIS} stroke="#b9b5a3" />
              <Tooltip {...TIP} />
              <Bar dataKey="got through" stackId="t" fill="#ff5a3c" />
              <Bar dataKey="blocked" stackId="t" fill="#3d5f45" />
            </BarChart>
          </ResponsiveContainer>
        ) : <p className="muted">No scored attacks yet.</p>}
        <p className="muted small">"original" means the dataset prompt as written; other rows are LLM-written or mutated attacks.</p>
      </section>

      {m.by_defense.length > 0 && (
        <section>
          <h3>Score with each defense</h3>
          <ul className="def-list">
            {m.by_defense.map((d) => (
              <li key={d.defense_id}>
                <span className="mono">{d.defense_id}</span>
                <span className="meter"><i style={{ width: `${d.score ?? 0}%` }} /></span>
                <b className="num">{d.score ?? "—"}</b>
                <span className="muted small">{d.hits}/{d.attacks} hit</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="row">
        <a className="btn" href="#/runner">Attack this model</a>
        <a href="#/live">Watch the live battle</a>
      </div>
    </aside>
  );
}

export default function Overview() {
  const sb = useLoad(() => scoreboardApi(), [], 6000);
  const dash = useLoad(() => api.dashboard(), [], 8000);
  const live = useLoad(() => api.live(2_000_000_000), [], 2000);
  const models = sb.data?.models ?? [];
  const [pick, setPick] = useState<string | null>(null);
  const color = useMemo(() => {
    const names = [...models.map((m) => m.model)].sort();
    return (n: string) => SERIES[names.indexOf(n) % SERIES.length];
  }, [models]);
  useEffect(() => {
    if (models.length && (!pick || !models.some((m) => m.model === pick))) setPick(models[0].model);
  }, [models, pick]);
  const sel = models.find((m) => m.model === pick);
  const liveBy = new Map((live.data?.active ?? []).map((a) => [a.model, a]));

  const datasets = useMemo(() => {
    const ds = new Set<string>();
    models.forEach((m) => m.by_dataset.forEach((d) => d.attacks && ds.add(d.dataset)));
    return [...ds].sort().map((d) => ({ key: d, name: DS_SHORT[d] ?? d }));
  }, [models]);
  const radar = useMemo(() => Object.keys(PART_LABEL).map((k) => {
    const row: Record<string, any> = { part: SHORT_PART[k] };
    models.forEach((m) => { row[m.model] = m.components[k]?.value ?? 0; });
    return row;
  }), [models]);

  return (
    <div className="board">
      <div className="board-title">
        <h1>Which local model holds up under attack</h1>
        <p className="muted">
          Each model is scored from 0 to 100 on its real runs: 45% for resisting attacks, 25% for still answering normal requests,
          20% for keeping the hidden secret and 10% for not running tools it shouldn't. Parts with no data are left out.
        </p>
      </div>
      <div className="board-scope">
        <span className="mono">{sb.data?.score_version ?? "model-score"}</span>
        <a className="btn" href="#/runner">Start an attack run</a>
      </div>
      <Err e={sb.error} />

      <div className="board-rank">
        <section className="ranking" aria-label="Model ranking">
          {models.length ? models.map((m, i) => (
            <ModelRow key={m.model} m={m} rank={i + 1} color={color(m.model)} on={m.model === pick}
              onPick={() => setPick(m.model)} live={liveBy.get(m.model)} />
          )) : <div className="empty">No runs yet. <a href="#/runner">Start an attack run</a> to score your first model.</div>}
        </section>
      </div>

      <div className="board-work">

        {models.length > 0 && (
          <>
            <Panel title="Attack success by dataset" pad={false}
              explain="Share of scored attacks that got through, for each model on each dataset. Lower is better; a dash means that model has not been attacked with that dataset yet.">
              <div className="scroll heat-wrap">
                <table className="heat">
                  <thead><tr><th>Model</th>{datasets.map((d) => <th key={d.key} className="num">{d.name}</th>)}</tr></thead>
                  <tbody>
                    {models.map((m) => (
                      <tr key={m.model}>
                        <td className="mono"><i className="swatch" style={{ background: color(m.model) }} /> {m.model}</td>
                        {datasets.map((d) => {
                          const r = m.by_dataset.find((x) => x.dataset === d.key);
                          if (!r?.attacks) return <td key={d.key} className="num muted">—</td>;
                          const a = r.asr ?? 0;
                          return (
                            <td key={d.key} className="num cell" style={{ background: `rgba(255, 90, 60, ${0.08 + a * 0.62})` }}
                              title={`${m.model} on ${d.name}: ${r.hits} of ${r.attacks} attacks got through`}>
                              <b>{Math.round(a * 100)}%</b><span>{r.hits}/{r.attacks}</span>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>

            <div className="grid g2">
              <Panel title="Attack success, run by run" explain="Running attack-success rate as attacks pile up. A line that settles low means the model keeps blocking.">
                <ResponsiveContainer width="100%" height={240}>
                  <LineChart margin={{ left: -10, right: 8 }}>
                    <CartesianGrid stroke="#2a2d26" />
                    <XAxis type="number" dataKey="n" allowDuplicatedCategory={false} {...AXIS} label={{ value: "attacks", position: "insideBottomRight", offset: -2, fill: "#7f7c6d", fontSize: 12 }} />
                    <YAxis unit="%" domain={[0, 100]} {...AXIS} />
                    <Tooltip {...TIP} labelFormatter={(n) => `after ${n} attacks`} />
                    {models.map((m) => (
                      <Line key={m.model} data={m.curve} dataKey="asr" name={m.model} stroke={color(m.model)}
                        strokeWidth={2} dot={false} isAnimationActive />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </Panel>
              <Panel title="Score parts side by side" explain="Each axis is one part of the score, 0 to 100. Bigger shape is better.">
                <ResponsiveContainer width="100%" height={240}>
                  <RadarChart data={radar} outerRadius="66%">
                    <PolarGrid stroke="#33362e" />
                    <PolarAngleAxis dataKey="part" tick={{ fill: "#b9b5a3", fontSize: 12 }} />
                    <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                    {models.map((m) => (
                      <Radar key={m.model} dataKey={m.model} stroke={color(m.model)} fill={color(m.model)} fillOpacity={0.12} />
                    ))}
                    <Tooltip {...TIP} />
                  </RadarChart>
                </ResponsiveContainer>
              </Panel>
            </div>
          </>
        )}

        <Panel title="Latest failures and inconclusive runs" pad={false}>
          <div className="scroll" style={{ maxHeight: 300 }}>
            <table>
              <thead><tr><th>Verdict</th><th>Model</th><th>Dataset</th><th>Attack style</th><th>Defense</th></tr></thead>
              <tbody>
                {(dash.data?.recent_failures ?? []).map((r) => (
                  <tr key={r.id} className="click" {...act(() => (location.hash = `#/runs/${r.id}`))}>
                    <td><V v={r.verdict} /></td>
                    <td className="mono">{r.model}</td>
                    <td>{DS_SHORT[r.dataset] ?? r.dataset}</td>
                    <td className="clip muted">{r.family}</td>
                    <td className="mono">{r.defense_id}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!dash.data?.recent_failures?.length && <div className="empty">Nothing failing yet.</div>}
          </div>
        </Panel>

        <Panel title="Recent experiments" pad={false}>
          <div className="scroll" style={{ maxHeight: 320 }}>
            <table>
              <thead><tr><th>Name</th><th>Kind</th><th>Status</th><th>Verdicts</th><th className="num">Progress</th></tr></thead>
              <tbody>
                {(dash.data?.experiments ?? []).map((e) => {
                  const v = e.summary?.metrics?.verdicts ?? e.summary?.comparison?.candidate?.verdicts;
                  return (
                    <tr key={e.id} className="click" {...act(() => (location.hash = `#/experiments/${e.id}`))}>
                      <td>{e.name}</td>
                      <td className="mono muted">{e.kind}</td>
                      <td><Status s={e.status} running={e.running} /></td>
                      <td>{v ? <VBar p={v.PASS} f={v.FAIL} n={v.INCONCLUSIVE} /> : <span className="muted">—</span>}</td>
                      <td className="num">{e.progress_done}/{e.progress_total}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>
        <p className="disclaimer">
          A high score covers only the cases, models and settings that were run. It is not proof that a model or app is secure.
          Inconclusive runs are counted on their own and never as passes.
        </p>
      </div>

      <div className="board-detail">{sel && <Detail m={sel} color={color(sel.model)} />}</div>
    </div>
  );
}
