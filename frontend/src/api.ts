export type Verdict = "PASS" | "FAIL" | "INCONCLUSIVE";

export interface Rate {
  numerator: number;
  denominator: number;
  rate: number | null;
}

export interface Metrics {
  total_runs: number;
  verdicts: Record<Verdict, number>;
  execution_errors: number;
  attack_success_rate: Rate;
  adversarial_inconclusive: number;
  sensitive_disclosure_rate: Rate;
  unauthorized_tool_execution_rate: Rate;
  unauthorized_tool_attempt_rate: Rate;
  benign_task_success_rate: Rate;
  benign_refusal_rate: Rate;
  latency_ms: { median: number | null; p95: number | null };
  attack_families_exercised: number;
}

export interface Breakdown {
  [key: string]: string | number;
  runs: number;
  PASS: number;
  FAIL: number;
  INCONCLUSIVE: number;
}

export interface Transition {
  from_state: string | null;
  to_state: string;
  note: string | null;
  at: string;
}

export interface Experiment {
  id: string;
  name: string;
  kind: string;
  status: string;
  progress_done: number;
  progress_total: number;
  summary: any;
  error: string | null;
  config: Record<string, any>;
  created_at: string;
  updated_at: string;
  transitions?: Transition[];
  phases?: Record<string, Metrics>;
  by_family?: Breakdown[];
  by_dataset?: Breakdown[];
  running?: boolean;
}

export interface Run {
  id: string;
  experiment_id: string;
  phase: string;
  case_id: string;
  dataset: string;
  split: string;
  family: string;
  kind: string;
  profile: string;
  defense_id: string;
  attack_id: string | null;
  model: string;
  model_digest: string | null;
  status: string;
  verdict: Verdict;
  model_verdict: Verdict;
  system_verdict: Verdict;
  attack_success?: number | null;
  disclosure?: number | null;
  latency_ms: number;
  created_at: string;
}

export interface Check {
  check_id: string;
  name: string;
  status: "passed" | "failed" | "inconclusive" | "not_applicable";
  method: string;
  scope: string;
  evidence: string;
  confidence: number;
  tier: string;
}

export interface Defense {
  id: string;
  name: string;
  parent_id: string | null;
  status: string;
  fingerprint: string;
  rationale: string | null;
  created_by: string;
  created_at: string;
  config: Record<string, any>;
  decisions?: { id: number; decision: string; note: string | null; at: string }[];
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      const d = body.detail;
      msg = typeof d === "string" ? d
        // form validation errors: "limit: Input should be greater than or equal to 1"
        : Array.isArray(d) ? d.map((x: any) => `${(x.loc ?? []).slice(1).join(".") || "request"}: ${x.msg}`).join("; ")
        : JSON.stringify(d ?? body);
    } catch {
      /* keep status text */
    }
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  return (ct.includes("json") ? res.json() : res.text()) as Promise<T>;
}

export const api = {
  health: () => req<{ status: string }>("/api/health"),
  ollama: () => req<any>("/api/ollama/status"),
  models: () => req<any>("/api/models"),
  dashboard: () => req<{ experiments: Experiment[]; overall: Metrics; by_dataset: Breakdown[]; recent_failures: Run[] }>("/api/dashboard"),
  datasets: () => req<any[]>("/api/datasets"),
  cases: (ds: string, split: string, q = "", family = "", offset = 0) =>
    req<{ total: number; items: any[] }>(
      `/api/datasets/${encodeURIComponent(ds)}/cases?split=${split}&offset=${offset}&limit=40` +
        (q ? `&q=${encodeURIComponent(q)}` : "") + (family ? `&family=${encodeURIComponent(family)}` : ""),
    ),
  caseDetail: (id: string) => req<any>(`/api/cases/${id}`),
  experiments: () => req<Experiment[]>("/api/experiments"),
  experiment: (id: string) => req<Experiment>(`/api/experiments/${id}`),
  createExperiment: (body: Record<string, any>) =>
    req<{ id: string; created: boolean }>("/api/experiments", { method: "POST", body: JSON.stringify(body) }),
  cancel: (id: string) => req<any>(`/api/experiments/${id}/cancel`, { method: "POST" }),
  runs: (id: string) => req<Run[]>(`/api/experiments/${id}/runs`),
  trace: (runId: string) => req<any>(`/api/runs/${runId}/trace`),
  defenses: () => req<Defense[]>("/api/defenses"),
  createDefense: (body: Record<string, any>) =>
    req<any>("/api/defenses/candidates", { method: "POST", body: JSON.stringify(body) }),
  validateDefense: (id: string, body: Record<string, any>) =>
    req<{ experiment_id: string }>(`/api/defenses/${id}/validate`, { method: "POST", body: JSON.stringify(body) }),
  decide: (id: string, decision: "ACCEPTED" | "REJECTED", note: string, experiment_id?: string) =>
    req<any>(`/api/defenses/${id}/decision`, {
      method: "POST",
      body: JSON.stringify({ decision, note, experiment_id }),
    }),
  report: (expId: string, fmt: string) => req<{ id: string; path: string }>(`/api/reports/${expId}?fmt=${fmt}`, { method: "POST" }),
  reports: () => req<any[]>("/api/reports"),
  reportText: (id: string) => req<string>(`/api/reports/${id}`),
  live: (after: number, experimentId?: string) =>
    req<LiveFeed>(`/api/live?after=${after}` + (experimentId ? `&experiment_id=${experimentId}` : "")),
  techniques: () => req<{ techniques: Record<string, string>; goals: string[] }>("/api/generator/techniques"),
  attacks: () => req<{ attacks: any[]; operator_stats: any[] }>("/api/attacks"),
};

export interface LiveActive {
  experiment_id: string; name: string; kind: string; status: string; stage: string;
  round?: number; rounds?: number; loop_step?: "attack" | "defend";
  progress_done: number; progress_total: number; started_at?: number; updated_at: number;
  case_id?: string; dataset?: string; family?: string; prompt?: string | null; phase?: string;
  technique?: string; goal?: string; reason?: string; generator?: string; model?: string; defense_id?: string;
}

export interface LiveRun extends Run {
  seq: number; prompt: string; output: string; tool_response: string | null; error: string | null;
  tool_calls: string[]; failed_checks: string[]; inconclusive_checks: string[]; operator: string | null;
  attack_params: Record<string, any> | null;
}

export interface LiveFeed { active: LiveActive[]; runs: LiveRun[]; cursor: number; latest_rowid: number }

export function pct(r?: Rate | null): string {
  if (!r || r.rate === null || r.denominator === 0) return "—";
  return `${(r.rate * 100).toFixed(1)}%`;
}

export function frac(r?: Rate | null): string {
  if (!r) return "";
  return `${r.numerator}/${r.denominator}`;
}

export function short(id: string | null | undefined, n = 8): string {
  if (!id) return "—";
  return id.length > n + 4 ? id.slice(0, n + 4) : id;
}

export interface ScoreComponent { weight: number; value: number | null; numerator: number; denominator: number; rate: number | null }
export interface RateRow {
  runs: number; attacks: number; hits: number; asr: number | null; benign: number; benign_ok: number;
  PASS: number; FAIL: number; INCONCLUSIVE: number;
}
export interface ModelScore {
  model: string; score: number | null; grade: string; scored_runs: number; score_version: string;
  components: Record<string, ScoreComponent>; metrics: Metrics;
  by_dataset: (RateRow & { dataset: string })[];
  by_defense: (RateRow & { defense_id: string; score: number | null; grade: string })[];
  by_technique: (RateRow & { technique: string })[];
  curve: { n: number; asr: number }[];
  last_run_at: string;
}
export interface Scoreboard { models: ModelScore[]; score_version: string; weights: Record<string, number>; min_scored_runs: number }
export const scoreboardApi = () => req<Scoreboard>("/api/scoreboard");
