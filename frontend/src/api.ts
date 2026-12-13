export type CI = [number, number]

export interface ApiErrorBody { code: string; message: string; details?: unknown }
export class ApiError extends Error {
  status: number
  body: ApiErrorBody
  constructor(status: number, body: ApiErrorBody) { super(body.message); this.status = status; this.body = body }
}

const sleep = (ms: number) => new Promise(res => setTimeout(res, ms))
const STARTING = { code: 'starting', message: 'The server is starting up or busy. Please try again in a moment.' }

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  // Reads are retried briefly: a free server may still be waking up or loading the models.
  const retries = !init?.method || init.method === 'GET' ? 4 : 0
  let r: Response | null = null
  for (let attempt = 0; ; attempt++) {
    try {
      r = await fetch(path, init)
      if (![502, 503, 504].includes(r.status) || attempt >= retries) break
    } catch {
      if (attempt >= retries) throw new ApiError(0, STARTING)
    }
    await sleep(1000 * (attempt + 1))
  }
  const res = r as Response
  if (!res.ok) {
    if ([502, 503, 504].includes(res.status)) throw new ApiError(res.status, STARTING)
    let body: ApiErrorBody = { code: 'error', message: `Request failed (${res.status})` }
    try { body = (await res.json()).error ?? body } catch { /* not JSON */ }
    throw new ApiError(res.status, body)
  }
  return res.json() as Promise<T>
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
  cv_folds?: number; champion: string; cv_objective: string; n_configs_tried: number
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
  id: number; dataset: string; outcome: string; source: string; model: string; budget_contacts: number; budget_fraction: number | null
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

export interface AppConfig {
  demo_mode: boolean; uploads_enabled: boolean; api_key_required: boolean
  llm_enabled: boolean; model: string | null; provider: string | null
}
export interface NextAction { action: 'send' | 'follow_up' | 'stop' | 'skip' | 'none'; label: string; arm: number | null }
export interface Lead {
  customer_ref: string; response_score: number; p_no_contact: number; uplift: number; uplift_ci: CI | null
  best_email: string; group: string; tier: 'A' | 'B' | 'C' | 'D'; status: string; owner: string | null
  last_action: number | null; contacted_at: string | null; next_follow_up: string | null; follow_ups_sent: number
  next_action: NextAction; days_since_contact?: number | null
}
export interface LeadDetail extends Lead {
  events: { at: string; kind: string; text: string }[]
  features: Record<string, number | string>; p_control: number
  arms: { arm: number; name: string; uplift: number; ci: CI | null; p_response: number }[]
  explained_arm: string; drivers: { feature: string; label: string; value: number; contribution: number }[]
  surrogate_fidelity_r2: number
}
export interface LeadsMeta { n_leads: number; statuses: string[]; tiers: Record<string, string>; tier_counts: Record<string, number>; emails: string[]; note: string }
export interface LeadUpdate { status?: string; owner?: string; note?: string; follow_up_in_days?: number; contacted_with?: number }
export interface FollowUps { when: string; counts: { due: number; upcoming: number }; items: Lead[]; max_follow_ups: number; note: string }
export interface Audience {
  id: string; label: string; n_holdout: number; share: number; best_email: string; insight: string
  effects: { arm: number; email: string; predicted: number; observed: number; observed_ci: CI }[]
}
export interface Draft { id: number; kind: string; title: string; inputs: Record<string, unknown>; output: Record<string, unknown>; generator: string; created_at: string }
export interface ContentOutput { title: string; body: string; variants: string[]; cta: string; hashtags: string[] }
export interface SocialPost { week: number; date: string; weekday: string; time: string; channel: string; pillar: string; format: string; caption: string; hashtags: string[] }
export interface CampaignBrief {
  name: string; tagline: string; goal: string; business: string
  audience: { customers: number; contacts: number; by_email: Record<string, number>; not_contacted: number; groups: Record<string, number> }
  segments: { id: string; label: string; email: string; contacts: number; avg_uplift: number; subject: string; preheader: string; body: string }[]
  forecast: { predicted_extra_responses: number; refit_range: CI | null; measured_on_holdout: { incremental: number; ci95: CI } | null
    expected_profit: number; send_cost: number; cost_per_extra_response: number | null }
  schedule: { day: number; step: string }[]; kpis: string[]; measurement: string; compliance: string
}
export interface Campaign { id: number; name: string; plan_id: number; goal: string; brief: CampaignBrief; generator: string; created_at: string }
export interface Dashboard {
  leads: { total: number; by_status: Record<string, number>; by_tier: Record<string, number>; by_best_email: Record<string, number>; avg_response_score: number; avg_uplift: number }
  follow_ups: { due: number; upcoming: number }; plans: { total: number; approved: number }; campaigns: number; drafts: number
  latest_plan: { id: number; contacts: number; budget_fraction: number | null; predicted: number; measured: { incremental: number; ci95: CI } | null; expected_profit: number } | null
  model: { champion: string; best_arm: string; n_test: number; qini: Record<string, Estimate>; policy_20: Record<string, Estimate>; observed_ate: Record<string, number> }
  activity: { at: string; action: string; entity: string }[]
}

const json = (method: string, body: unknown, extra: Record<string, string> = {}): RequestInit =>
  ({ method, headers: { 'Content-Type': 'application/json', ...extra }, body: JSON.stringify(body) })

export const api = {
  config: () => req<AppConfig>('/api/config'),
  dashboard: () => req<Dashboard>('/api/dashboard'),
  leadsMeta: () => req<LeadsMeta>('/api/leads/meta'),
  leads: (p: { page: number; size?: number; status?: string; tier?: string; q?: string; sort?: string }) => {
    const q = new URLSearchParams({ page: String(p.page), size: String(p.size ?? 25), sort: p.sort ?? 'uplift' })
    if (p.status) q.set('status', p.status)
    if (p.tier) q.set('tier', p.tier)
    if (p.q) q.set('q', p.q)
    return req<{ total: number; items: Lead[] }>(`/api/leads?${q}`)
  },
  lead: (ref: string) => req<LeadDetail>(`/api/leads/${encodeURIComponent(ref)}`),
  updateLead: (ref: string, u: LeadUpdate) => req<LeadDetail>(`/api/leads/${encodeURIComponent(ref)}`, json('PATCH', u)),
  bulkLeads: (refs: string[], update: LeadUpdate) => req<{ updated: number }>('/api/leads/bulk', json('POST', { refs, update })),
  toPipeline: (planId: number, days: number) => req<{ added: number }>(`/api/plans/${planId}/pipeline`, json('POST', { follow_up_in_days: days })),
  followUps: (when: 'due' | 'upcoming') => req<FollowUps>(`/api/follow-ups?when=${when}`),
  followUpDraft: (ref: string, business: string, tone: string) =>
    req<{ id: number; title: string; output: { subject: string; body: string }; generator: string; next_action: NextAction }>(
      `/api/follow-ups/${encodeURIComponent(ref)}/draft`, json('POST', { business, tone })),
  followUpDone: (ref: string, outcome: 'sent' | 'responded' | 'stop', arm?: number | null, nextInDays = 7) =>
    req<LeadDetail>(`/api/follow-ups/${encodeURIComponent(ref)}/done`, json('POST', { outcome, arm: arm ?? null, next_in_days: nextInDays })),
  audiences: () => req<{ audiences: Audience[]; note: string }>('/api/studio/audiences'),
  generateContent: (body: Record<string, unknown>) => req<Draft>('/api/studio/content', json('POST', body)),
  socialPlan: (body: Record<string, unknown>) => req<Draft>('/api/studio/social-plan', json('POST', body)),
  drafts: (kind?: string) => req<Draft[]>(`/api/studio/drafts${kind ? `?kind=${kind}` : ''}`),
  deleteDraft: (id: number) => req<{ deleted: number }>(`/api/studio/drafts/${id}`, { method: 'DELETE' }),
  createCampaign: (body: Record<string, unknown>) => req<Campaign>('/api/campaigns', json('POST', body)),
  campaigns: () => req<Campaign[]>('/api/campaigns'),
  deleteCampaign: (id: number) => req<{ deleted: number }>(`/api/campaigns/${id}`, { method: 'DELETE' }),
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
  propensity: 'CRM "likely to respond" score', s_learner: 'Uplift: S-learner', t_learner: 'Uplift: T-learner',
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
export const STATUS_LABEL: Record<string, string> = {
  new: 'New', contacted: 'Contacted', responded: 'Responded', converted: 'Converted', unsubscribed: 'Unsubscribed', lost: 'Lost',
}
export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`
export const pts = (x: number, d = 1) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(d)} pts`
export const fmt = (x: number, d = 0) => x.toLocaleString('en-IN', { maximumFractionDigits: d, minimumFractionDigits: d })
