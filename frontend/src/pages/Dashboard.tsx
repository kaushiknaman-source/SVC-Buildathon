import { ArrowRight } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmt, pct, pts, STATUS_LABEL, STRATEGY_LABEL } from '../api'
import { useGo } from '../config'
import { Card, ErrorBox, IntervalBar, Loading, Note, Stat } from '../ui'
import { useAsync } from '../useAsync'

const TIER_COLORS: Record<string, string> = { A: '#059669', B: '#2563eb', C: '#94a3b8', D: '#e11d48' }
const ACTION_LABEL: Record<string, string> = {
  create_plan: 'Plan built', approve_plan: 'Plan approved', export_plan: 'Target list exported', plan_to_pipeline: 'Targets added to pipeline',
  update_lead: 'Lead updated', bulk_update_leads: 'Leads updated in bulk', follow_up: 'Follow-up logged', generate_content: 'Content drafted',
  create_campaign: 'Campaign generated', delete_draft: 'Draft deleted', delete_campaign: 'Campaign deleted', upload: 'Customer list uploaded',
}

export default function Dashboard() {
  const go = useGo()
  const { data: d, error, loading } = useAsync(() => api.dashboard(), [])
  if (loading) return <Loading />
  if (error || !d) return <ErrorBox error={error} />
  const tiers = Object.entries(d.leads.by_tier).map(([t, v]) => ({ name: `Tier ${t}`, tier: t, value: v }))
  const m = d.model
  const policyRows = Object.entries(m.policy_20)
  const lo = Math.min(0, ...policyRows.map(([, e]) => e.ci[0])), hi = Math.max(...policyRows.map(([, e]) => e.ci[1]))
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Business dashboard</h1>
        <p className="mt-1 text-sm text-slate-500">Pipeline, campaigns and model quality at a glance.</p>
      </header>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Leads" value={fmt(d.leads.total)} sub={`${fmt(d.leads.by_tier.A ?? 0)} in tier A (contact first)`} />
        <Stat label="Follow-ups due" tone={d.follow_ups.due > 0 ? 'brand' : 'default'} value={fmt(d.follow_ups.due)} sub={`${fmt(d.follow_ups.upcoming)} upcoming`} />
        <Stat label="Plans approved" value={`${fmt(d.plans.approved)} / ${fmt(d.plans.total)}`} sub="approved / built" />
        <Stat label="Campaigns · drafts" value={`${fmt(d.campaigns)} · ${fmt(d.drafts)}`} sub="generated campaigns · content drafts" />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Lead pipeline" action={<LinkBtn onClick={() => go('leads')}>Leads</LinkBtn>}>
          <Pipeline counts={d.leads.by_status} total={d.leads.total} />
        </Card>
        <Card title="AI lead scoring: priority tiers" subtitle="Ranked by the extra response an e-mail is expected to cause">
          <div className="h-56">
            <ResponsiveContainer>
              <BarChart data={tiers} margin={{ left: 8, right: 8, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 12 }} /><YAxis tick={{ fontSize: 12 }} />
                <Tooltip formatter={v => fmt(Number(v))} />
                <Bar dataKey="value" name="Leads" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  {tiers.map(t => <Cell key={t.tier} fill={TIER_COLORS[t.tier]} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-xs text-slate-500">Average lead: {pct(d.leads.avg_response_score)} chance to visit if e-mailed, {pts(d.leads.avg_uplift)} of that caused by the e-mail.
            Best e-mail: {Object.entries(d.leads.by_best_email).map(([k, v]) => `${k} for ${fmt(v)}`).join(', ')}.</p>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Campaign value at a 20% budget" subtitle={`Extra visits per 1,000 customers, measured on ${fmt(m.n_test)} held-out customers (95% CI)`}
          action={<LinkBtn onClick={() => go('models')}>Model lab</LinkBtn>}>
          <div className="space-y-3">
            {policyRows.map(([k, e]) => (
              <div key={k} className="grid grid-cols-[minmax(8rem,12rem)_1fr_6rem] items-center gap-3 text-sm">
                <div className={k === m.champion ? 'font-semibold text-brand-700' : ''}>{STRATEGY_LABEL[k]}</div>
                <IntervalBar value={e.value} ci={e.ci} min={lo} max={hi} highlight={k === m.champion} />
                <div className="num text-right">{e.value.toFixed(1)} <span className="text-xs text-slate-400">[{e.ci[0].toFixed(0)}, {e.ci[1].toFixed(0)}]</span></div>
              </div>))}
          </div>
          <div className="mt-3"><Note>On this small test set the intervals overlap at 20%, so no strategy is a clear winner here; the larger Criteo benchmark and cross-validation are in the Model lab.</Note></div>
        </Card>
        <Card title="Latest plan" action={<LinkBtn onClick={() => go('planner')}>Planner</LinkBtn>}>
          {!d.latest_plan ? <p className="text-sm text-slate-500">No plan yet. Build one in the campaign planner.</p> : (
            <div className="grid grid-cols-2 gap-3 text-sm">
              <Mini label="Customers to contact" value={fmt(d.latest_plan.contacts)} />
              <Mini label="Expected profit" value={`₹${fmt(d.latest_plan.expected_profit)}`} />
              <Mini label="Predicted extra visits" value={fmt(d.latest_plan.predicted)} />
              <Mini label="Measured extra visits" value={d.latest_plan.measured ? `${fmt(d.latest_plan.measured.incremental)} [${fmt(d.latest_plan.measured.ci95[0])}, ${fmt(d.latest_plan.measured.ci95[1])}]` : '—'} />
            </div>
          )}
          <div className="mt-4 border-t border-slate-100 pt-3">
            <div className="text-xs font-medium uppercase text-slate-500">Average effect of each e-mail (held-out test set)</div>
            <div className="mt-2 flex flex-wrap gap-4 text-sm">{Object.entries(m.observed_ate).map(([k, v]) => <span key={k}>{k}: <strong className="num">{pts(v)}</strong></span>)}</div>
          </div>
        </Card>
      </div>

      <Card title="Recent activity">
        {d.activity.length === 0 ? <p className="text-sm text-slate-500">Nothing yet.</p> : (
          <ul className="divide-y divide-slate-100 text-sm">
            {d.activity.map((a, i) => (
              <li key={i} className="flex justify-between gap-3 py-2"><span>{ACTION_LABEL[a.action] ?? a.action} <span className="text-xs text-slate-400">{a.entity}</span></span>
                <span className="text-xs text-slate-500">{new Date(a.at).toLocaleString()}</span></li>))}
          </ul>
        )}
      </Card>
    </div>
  )
}

const STAGE_COLOR: Record<string, string> = {
  new: 'bg-slate-400', contacted: 'bg-brand-500', responded: 'bg-emerald-500', converted: 'bg-violet-500', unsubscribed: 'bg-rose-400', lost: 'bg-amber-400',
}

function Pipeline({ counts, total }: { counts: Record<string, number>; total: number }) {
  const reached = total - (counts.new ?? 0)
  const responded = (counts.responded ?? 0) + (counts.converted ?? 0)
  return (
    <div>
      <div className="space-y-2.5">
        {Object.entries(STATUS_LABEL).map(([k, label]) => {
          const n = counts[k] ?? 0
          return (
            <div key={k} className="grid grid-cols-[7rem_1fr_5rem] items-center gap-3 text-sm">
              <span className="text-slate-600">{label}</span>
              <div className="h-2.5 rounded-full bg-slate-100"><div className={`h-2.5 rounded-full ${STAGE_COLOR[k]}`} style={{ width: n ? `max(4px, ${(n / total) * 100}%)` : 0 }} /></div>
              <span className="num text-right font-medium">{fmt(n)}</span>
            </div>)
        })}
      </div>
      <div className="mt-4 grid grid-cols-2 gap-3 text-sm">
        <Mini label="Leads reached" value={`${fmt(reached)} (${pct(reached / Math.max(total, 1))})`} />
        <Mini label="Responded or converted" value={reached ? `${fmt(responded)} (${pct(responded / reached)} of reached)` : '—'} />
      </div>
      <p className="mt-3 text-xs text-slate-500">Responses are counted as people record them on the Leads and Follow-ups pages; nothing is simulated.</p>
    </div>
  )
}

function Mini({ label, value }: { label: string; value: string }) {
  return <div className="rounded-lg bg-slate-50 p-3"><div className="text-xs text-slate-500">{label}</div><div className="num mt-0.5 font-semibold text-slate-900">{value}</div></div>
}

function LinkBtn({ onClick, children }: { onClick: () => void; children: string }) {
  return <button onClick={onClick} className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs font-medium text-brand-700 hover:underline">{children}<ArrowRight className="h-3 w-3" /></button>
}
