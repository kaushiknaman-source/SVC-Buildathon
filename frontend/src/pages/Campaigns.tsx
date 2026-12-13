import { Rocket, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, fmt, GROUP_LABEL, pts, type Campaign } from '../api'
import { useGo } from '../config'
import {
  Badge, Button, Card, CopyButton, Empty, ErrorBox, Field, GeneratorBadge, Loading, NumberInput, Select, Stat, TextInput,
} from '../ui'
import { AiStatus, useBusiness } from './Studio'

const TONES = ['friendly', 'professional', 'playful', 'premium', 'warm and personal'].map(t => ({ value: t, label: t[0].toUpperCase() + t.slice(1) }))

export default function Campaigns() {
  const [business, setBusiness] = useBusiness()
  const [goal, setGoal] = useState('Bring past customers back to the website')
  const [tone, setTone] = useState('friendly')
  const [offer, setOffer] = useState('')
  const [budget, setBudget] = useState(20)
  const [value, setValue] = useState(100)
  const [cost, setCost] = useState(2)
  const [holdout, setHoldout] = useState('0.1')
  const [current, setCurrent] = useState<Campaign | null>(null)
  const [list, setList] = useState<Campaign[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const loadList = () => api.campaigns().then(setList).catch(setError)
  useEffect(() => { loadList() }, [])
  const generate = async () => {
    setBusy(true); setError(null)
    try {
      const c = await api.createCampaign({ business, goal, tone, offer: offer || null, budget_fraction: budget / 100,
        value_per_response: value, cost_per_contact: cost, holdout_share: +holdout })
      setCurrent(c); loadList()
    } catch (e) { setError(e) } finally { setBusy(false) }
  }
  const remove = async (id: number) => {
    try { await api.deleteCampaign(id); if (current?.id === id) setCurrent(null); loadList() } catch (e) { setError(e) }
  }
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">AI campaign generator</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-500">Describe the goal and budget. The uplift model chooses who to e-mail and with which message;
          the generator turns that into a ready-to-run campaign: segments, copy for each, a schedule, KPIs and a control group so the real effect can be measured.</p>
      </header>
      <AiStatus />
      <Card title="New campaign">
        <div className="grid gap-4 md:grid-cols-3">
          <Field label="Business name"><TextInput value={business} onChange={setBusiness} maxLength={100} /></Field>
          <div className="md:col-span-2"><Field label="Goal"><TextInput value={goal} onChange={setGoal} maxLength={200} /></Field></div>
          <Field label={`Contact budget: ${budget}% of customers`}>
            <input type="range" min={5} max={100} step={5} value={budget} onChange={e => setBudget(+e.target.value)} className="mt-4 w-full accent-brand-600" /></Field>
          <Field label="Value of one extra visit (₹)"><NumberInput value={value} onChange={setValue} min={1} /></Field>
          <Field label="Cost per e-mail (₹)"><NumberInput value={cost} onChange={setCost} min={0} /></Field>
          <Field label="Tone"><Select value={tone} onChange={setTone} options={TONES} /></Field>
          <Field label="Offer (optional, used exactly)"><TextInput value={offer} onChange={setOffer} maxLength={200} /></Field>
          <Field label="Control group" hint="Kept un-emailed to measure the true effect.">
            <Select value={holdout} onChange={setHoldout} options={['0.05', '0.1', '0.2'].map(v => ({ value: v, label: `${Math.round(+v * 100)}% of targets` }))} /></Field>
        </div>
        <div className="mt-4"><Button onClick={generate} disabled={busy || !business.trim() || !goal.trim()}><Rocket className="h-4 w-4" />{busy ? 'Generating…' : 'Generate campaign'}</Button></div>
        {error ? <div className="mt-3"><ErrorBox error={error} /></div> : null}
      </Card>

      {current && <CampaignView c={current} />}

      <Card title="Saved campaigns">
        {!list ? <Loading /> : list.length === 0 ? <Empty>No campaigns yet.</Empty> : (
          <ul className="divide-y divide-slate-100">
            {list.map(c => (
              <li key={c.id} className="flex flex-wrap items-center justify-between gap-2 py-3">
                <button onClick={() => setCurrent(c)} className="text-left">
                  <div className="text-sm font-medium text-slate-900">{c.name}</div>
                  <div className="text-xs text-slate-500">{fmt(c.brief.audience.contacts)} contacts · {new Date(c.created_at).toLocaleString()}</div>
                </button>
                <div className="flex items-center gap-2"><GeneratorBadge generator={c.generator} />
                  <button onClick={() => remove(c.id)} aria-label="Delete campaign" className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"><Trash2 className="h-4 w-4" /></button></div>
              </li>))}
          </ul>
        )}
      </Card>
    </div>
  )
}

function CampaignView({ c }: { c: Campaign }) {
  const go = useGo()
  const b = c.brief
  const f = b.forecast
  return (
    <div className="space-y-4">
      <Card>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold text-slate-900">{b.name}</h2>
            <p className="mt-1 text-sm text-slate-600">{b.tagline}</p>
            <p className="mt-1 text-xs text-slate-500">Goal: {b.goal}</p>
          </div>
          <GeneratorBadge generator={c.generator} />
        </div>
      </Card>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Customers to e-mail" value={fmt(b.audience.contacts)} sub={Object.entries(b.audience.by_email).filter(([k]) => k !== 'No email').map(([k, v]) => `${fmt(v)} ${k.toLowerCase()}`).join(' · ')} />
        <Stat label="Predicted extra visits" tone="brand" value={fmt(f.predicted_extra_responses)} sub={f.refit_range ? `refit range ${fmt(f.refit_range[0])}–${fmt(f.refit_range[1])}` : undefined} />
        <Stat label="Measured on held-out customers" tone={f.measured_on_holdout && f.measured_on_holdout.ci95[0] > 0 ? 'good' : 'default'}
          value={f.measured_on_holdout ? fmt(f.measured_on_holdout.incremental) : '—'}
          sub={f.measured_on_holdout ? `95% CI ${fmt(f.measured_on_holdout.ci95[0])} to ${fmt(f.measured_on_holdout.ci95[1])}` : undefined} />
        <Stat label="Expected profit" value={`₹${fmt(f.expected_profit)}`} sub={`send cost ₹${fmt(f.send_cost)}${f.cost_per_extra_response ? ` · ₹${fmt(f.cost_per_extra_response, 1)} per extra visit` : ''}`} />
      </div>
      <Card title="Segments and messages" subtitle="Who the uplift model chose, the e-mail each segment gets, and the copy for it.">
        <div className="space-y-4">
          {b.segments.map(s => (
            <div key={s.id} className="rounded-lg border border-slate-200 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2"><strong className="text-sm">{s.label}</strong><Badge tone="blue">{s.email}</Badge>
                  <span className="text-xs text-slate-500">{fmt(s.contacts)} customers · {pts(s.avg_uplift)} expected visit chance</span></div>
                <CopyButton text={`Subject: ${s.subject}\nPreheader: ${s.preheader}\n\n${s.body}`} label="Copy e-mail" />
              </div>
              <div className="mt-3 text-sm"><span className="text-xs uppercase text-slate-500">Subject </span><strong>{s.subject}</strong></div>
              <div className="text-xs text-slate-500">{s.preheader}</div>
              <p className="mt-2 whitespace-pre-line text-sm text-slate-700">{s.body}</p>
            </div>))}
        </div>
        <p className="mt-3 text-xs text-slate-500">Not e-mailed: {fmt(b.audience.not_contacted)} customers.
          Groups: {Object.entries(b.audience.groups).map(([g, n]) => `${GROUP_LABEL[g]} ${fmt(n)}`).join(' · ')}.</p>
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Schedule">
          <ol className="space-y-3 border-l border-slate-200 pl-4">
            {b.schedule.map(s => <li key={s.day} className="text-sm"><div className="text-xs font-semibold uppercase text-brand-700">Day {s.day}</div>{s.step}</li>)}
          </ol>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button small tone="secondary" onClick={() => go('planner')}>Review targets in the planner</Button>
            <Button small tone="secondary" onClick={() => go('followups')}>Open follow-up assistant</Button>
          </div>
        </Card>
        <Card title="How success is measured">
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-700">{b.kpis.map(k => <li key={k}>{k}</li>)}</ul>
          <p className="mt-3 text-sm text-slate-700">{b.measurement}</p>
          <p className="mt-3 text-xs text-slate-500">{b.compliance}</p>
        </Card>
      </div>
    </div>
  )
}
