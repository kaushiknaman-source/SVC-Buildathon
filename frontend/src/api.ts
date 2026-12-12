export type CI = [number, number]

export interface ApiErrorBody { code: string; message: string; details?: unknown }
export class ApiError extends Error {
  status: number
  body: ApiErrorBody
  constructor(status: number, body: ApiErrorBody) { super(body.message); this.status = status; this.body = body }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init)
  if (!r.ok) {
    let body: ApiErrorBody = { code: 'error', message: `Request failed (${r.status})` }
    try { body = (await r.json()).error ?? body } catch { /* not JSON */ }
    throw new ApiError(r.status, body)
  }
  return r.json() as Promise<T>
}

const keyHeader = (key: string): Record<string, string> => ({ 'X-API-Key': key })

export interface DatasetInfo {
  name: string; licence: string; citation: string; arms: string[]; outcomes: string[]
  primary_outcome: string; features: string[]; trained_outcomes: string[]
}
export interface Profile {
  dataset: string; n_rows: number
  arms: { arm: number; name: string; n: number; rates: Record<string, number> }[]
  effects: { arm: string; outcome: string; effect: number; ci: CI; p_value: number | null }[]
  balance: Record<string, Record<string, number>>
  licence: string; citation: string
}
export interface Estimate { value: number; ci: CI }
export interface ArmEval {
  qini_x1000: Estimate; uplift_at_10: Estimate; uplift_at_20: Estimate; uplift_at_30: Estimate
  calibration?: { bin: number; n: number; predicted: number; observed: number }[]
  qini_curve: { frac: number[]; incremental: number[] }
}
export interface LearnerEval {
  config: Record<string, unknown>; cv_qini_x1000: number
  arms: Record<string, ArmEval>
  policy: Record<string, { incremental_per_1000: Estimate; share_by_arm: number[] }>
}
export interface Evaluation {
  champion: string; cv_objective: string; n_configs_tried: number
  cv_policy: { n_dev: number; metric: string; caveat: string; policy: Record<string, Record<string, Estimate>> } | null
  cv_leaderboard: { learner: string; cv_qini_x1000: number; kind: 'baseline' | 'uplift'; config: Record<string, unknown> }[]
  test: {
    n_test: number; n_test_evaluations: number; arm_names: string[]; observed_ate: Record<string, number>
    selected_strategy_by_cv: string; champion_uplift_learner: string; bootstrap_samples: number
    learners: Record<string, LearnerEval>; paired_differences_per_1000: Record<string, Estimate>
  }
}
export interface StrategyResult { strategy: string; incremental_responses: number; ci: CI; contacts: number; n_customers: number }
export interface PlanSummary {
  id: number; dataset: string; outcome: string; source: string; model: string; budget_contacts: number
  cost_per_contact: number; value_per_response: number; status: string; created_at: string; approved_by: string | null
  n_customers: number; contacts: number; contacts_by_arm: Record<string, number>; groups: Record<string, number>
  predicted_incremental: number; predicted_incremental_ci90: CI | null; expected_profit: number
  measured: { incremental: number; ci95: CI; note: string } | null
  strategy_comparison: StrategyResult[] | null
}
export interface Recommendation {
  customer_ref: string; action: number; action_name: string; uplift: number; uplift_ci: CI | null
  expected_profit: number; group: string; rank: number
}
export interface CustomerDetail {
  customer_ref: string; features: Record<string, number | string>; action: number; action_name: string; group: string
  p_control: number; arms: { arm: number; name: string; uplift: number; ci: CI | null }[]
  explained_arm: string; drivers: { feature: string; label: string; value: number; contribution: number }[]
  surrogate_fidelity_r2: number
}
export interface SegmentRules {
  arm: string; surrogate_fidelity_r2: number
  rules: { rule: string; predicted_uplift: number; observed_uplift_holdout: number; n_holdout: number }[]
}

export const api = {
  datasets: () => req<DatasetInfo[]>('/api/datasets'),
  profile: (ds: string) => req<Profile>(`/api/datasets/${ds}/profile`),
  evaluation: (ds: string) => req<Evaluation>(`/api/models/${ds}/evaluation`),
  segments: (ds: string, arm: number) => req<SegmentRules>(`/api/models/${ds}/segments?arm=${arm}`),
  createPlan: (body: { dataset: string; source: string; budget_fraction: number; cost_per_contact: number; value_per_response: number }) =>
    req<PlanSummary>('/api/plans', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  recommendations: (id: number, page: number, group?: string, contacted?: boolean) => {
    const q = new URLSearchParams({ page: String(page), size: '25' })
    if (group) q.set('group', group)
    if (contacted !== undefined) q.set('contacted', String(contacted))
    return req<{ total: number; items: Recommendation[] }>(`/api/plans/${id}/recommendations?${q}`)
  },
  customer: (id: number, ref: string) => req<CustomerDetail>(`/api/plans/${id}/customers/${ref}`),
  approve: (id: number, approvedBy: string, key: string) =>
    req<PlanSummary>(`/api/plans/${id}/approve`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', ...keyHeader(key) }, body: JSON.stringify({ approved_by: approvedBy }),
    }),
  exportUrl: (id: number) => `/api/plans/${id}/export`,
  upload: async (file: File, key: string) => {
    const fd = new FormData()
    fd.append('file', file)
    return req<{ id: number; n_rows: number }>('/api/uploads?dataset=hillstrom', { method: 'POST', headers: keyHeader(key), body: fd })
  },
}

export const STRATEGY_LABEL: Record<string, string> = {
  contact_everyone: 'Contact everyone', random: 'Random targeting', blanket: 'Best email to random customers',
  propensity: 'CRM "likely to buy" score', s_learner: 'Uplift: S-learner', t_learner: 'Uplift: T-learner',
  transformed_outcome: 'Uplift: transformed outcome', x_learner: 'Uplift: X-learner', dr_learner: 'Uplift: DR-learner',
}
export const GROUP_LABEL: Record<string, string> = {
  persuadable: 'Persuadable', sure_thing: 'Sure thing', lost_cause: 'Lost cause', sleeping_dog: 'Sleeping dog',
}
export const GROUP_HELP: Record<string, string> = {
  persuadable: 'Contacting them clearly increases the chance they respond.',
  sure_thing: 'Likely to respond anyway: contacting them adds little.',
  lost_cause: 'Unlikely to respond either way.',
  sleeping_dog: 'Contacting them is estimated to reduce their response.',
}
export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`
export const pts = (x: number, d = 1) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(d)} pts`
export const fmt = (x: number, d = 0) => x.toLocaleString('en-IN', { maximumFractionDigits: d, minimumFractionDigits: d })
