import { CheckCircle2, Download, Play, Upload, Users, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import {
  api, fmt, GROUP_HELP, GROUP_LABEL, pct, pts, STRATEGY_LABEL,
  type CustomerDetail, type PlanSummary, type Recommendation,
} from '../api'
import { useConfig, useGo } from '../config'
import { Badge, Button, Card, ErrorBox, GROUP_TONE, IntervalBar, Loading, Note, NumberInput, Stat } from '../ui'

const KEY_STORE = 'incremental.apiKey'

export default function Planner() {
  const [budget, setBudget] = useState(20)
  const [value, setValue] = useState(100)
  const [cost, setCost] = useState(2)
  const [source, setSource] = useState('holdout')
  const [plan, setPlan] = useState<PlanSummary | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const run = async (src = source) => {
    setBusy(true); setError(null)
    try {
      setPlan(await api.createPlan({ dataset: 'hillstrom', source: src, budget_fraction: budget / 100, cost_per_contact: cost, value_per_response: value }))
    } catch (e) { setError(e) } finally { setBusy(false) }
  }
  // build a first plan on load
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { run() }, [])

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Campaign planner</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-500">Choose a budget. Incremental decides <strong>who</strong> to contact and
          <strong> which e-mail</strong> to send, by the estimated <em>extra</em> visits each contact causes, not by who would visit anyway.</p>
      </header>

      <Card>
        <div className="grid gap-5 md:grid-cols-[1.4fr_1fr_1fr_auto] md:items-end">
          <label className="block">
            <span className="flex justify-between text-sm font-medium"><span>Contact budget</span><span className="num text-brand-700">{budget}% of customers</span></span>
            <input type="range" min={5} max={100} step={5} value={budget} onChange={e => setBudget(+e.target.value)}
              className="mt-3 w-full accent-brand-600" aria-label="Contact budget percent" />
          </label>
          <label className="block text-sm font-medium">Value of one extra visit (₹)<NumberInput value={value} onChange={setValue} min={1} /></label>
          <label className="block text-sm font-medium">Cost per e-mail (₹)<NumberInput value={cost} onChange={setCost} min={0} /></label>
          <button onClick={() => run()} disabled={busy}
            className="inline-flex h-10 items-center justify-center gap-2 rounded-lg bg-brand-600 px-5 text-sm font-semibold text-white shadow-sm hover:bg-brand-700 disabled:opacity-60">
            <Play className="h-4 w-4" />{busy ? 'Planning…' : 'Build plan'}
          </button>
        </div>
        <SourcePicker source={source} onChange={s => { setSource(s); run(s) }} />
      </Card>

      {plan && !busy && (Math.round((plan.budget_fraction ?? 0) * 100) !== budget || plan.value_per_response !== value || plan.cost_per_contact !== cost) && (
        <div role="status" className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
          The inputs changed since this plan was built. Press <strong>Build plan</strong> to update the numbers below.</div>
      )}
      {error ? <ErrorBox error={error} /> : null}
      {!plan && busy && <Loading label="Scoring customers…" />}
      {plan && <PlanView plan={plan} onApproved={setPlan} key={plan.id} />}
    </div>
  )
}

function SourcePicker({ source, onChange }: { source: string; onChange: (s: string) => void }) {
  const cfg = useConfig()
  const [err, setErr] = useState<unknown>(null)
  const [uploading, setUploading] = useState(false)
  const onFile = async (f: File | undefined) => {
    if (!f) return
    const key = cfg.api_key_required ? (sessionStorage.getItem(KEY_STORE) || window.prompt('API key (from your .env file) to upload data') || '') : ''
    if (cfg.api_key_required && !key) return
    setUploading(true); setErr(null)
    try {
      const up = await api.upload(f, key)
      sessionStorage.setItem(KEY_STORE, key)
      onChange(`upload:${up.id}`)
    } catch (e) { setErr(e) } finally { setUploading(false) }
  }
  return (
    <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-4 text-sm">
      <span className="text-slate-500">Customers:</span>
      <button onClick={() => onChange('holdout')}
        className={`rounded-full px-3 py-1 ${source === 'holdout' ? 'bg-brand-50 font-medium text-brand-700' : 'text-slate-600 hover:bg-slate-100'}`}>
        Held-out test customers (12,800, outcomes known)
      </button>
      {cfg.uploads_enabled ? (
        <label className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1 ${source.startsWith('upload') ? 'bg-brand-50 font-medium text-brand-700' : 'text-slate-600 hover:bg-slate-100'}`}>
          <Upload className="h-3.5 w-3.5" />{uploading ? 'Uploading…' : source.startsWith('upload') ? 'Your uploaded list' : 'Upload your customer list (CSV)'}
          <input type="file" accept=".csv" className="sr-only" onChange={e => { onFile(e.target.files?.[0]); e.target.value = '' }} />
        </label>
      ) : (
        <span className="inline-flex items-center gap-1.5 px-3 py-1 text-slate-400" title="Run the app locally to upload your own customer list">
          <Upload className="h-3.5 w-3.5" />Uploads are off in the public demo</span>
      )}
      {cfg.uploads_enabled && <span className="w-full text-xs text-slate-400">CSV columns: recency, history, mens, womens, zip_code (Urban/Suburban/Rural), newbie, channel (Phone/Web/Multichannel). No names, e-mails or phone numbers.</span>}
      {err ? <div className="w-full"><ErrorBox error={err} /></div> : null}
    </div>
  )
}

function PlanView({ plan, onApproved }: { plan: PlanSummary; onApproved: (p: PlanSummary) => void }) {
  const arms = Object.entries(plan.contacts_by_arm).filter(([k]) => k !== 'No email')
  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Customers to contact" value={fmt(plan.contacts)} sub={arms.map(([k, v]) => `${fmt(v)} ${k.toLowerCase()}`).join(' · ')} />
        <Stat label="Predicted extra visits" tone="brand" value={fmt(plan.predicted_incremental)}
          sub={plan.predicted_incremental_ci90 ? `model refit range ${fmt(plan.predicted_incremental_ci90[0])}–${fmt(plan.predicted_incremental_ci90[1])} (excludes model error)` : 'model estimate'} />
        {plan.measured ? (
          <Stat label="Measured extra visits" tone={plan.measured.ci95[0] > 0 ? 'good' : 'default'} value={fmt(plan.measured.incremental)}
            sub={`95% CI ${fmt(plan.measured.ci95[0])} to ${fmt(plan.measured.ci95[1])} · held-out data`} />
        ) : <Stat label="Measured extra visits" value="—" sub="Needs campaign results with a random holdout" />}
        <Stat label="Expected profit" value={`₹${fmt(plan.expected_profit)}`} sub={`at ₹${plan.value_per_response}/visit, ₹${plan.cost_per_contact}/e-mail`} />
      </div>

      {plan.strategy_comparison && <StrategyComparison plan={plan} />}
      <Groups plan={plan} />
      <RecommendationTable plan={plan} />
      <ApprovalBar plan={plan} onApproved={onApproved} />
    </>
  )
}

function StrategyComparison({ plan }: { plan: PlanSummary }) {
  const rows = useMemo(() => {
    const comp = plan.strategy_comparison!
    const keep = ['contact_everyone', 'random', 'blanket', 'propensity', plan.model]
    return comp.filter(r => keep.includes(r.strategy))
  }, [plan])
  const lo = Math.min(0, ...rows.map(r => r.ci[0]))
  const hi = Math.max(...rows.map(r => r.ci[1]))
  const ours = rows.find(r => r.strategy === plan.model)
  const best = rows.filter(r => r.strategy !== 'contact_everyone').reduce((a, b) => (b.incremental_responses > a.incremental_responses ? b : a))
  const overlaps = ours && rows.some(r => r.strategy !== plan.model && r.strategy !== 'contact_everyone' && r.ci[1] >= ours.ci[0] && r.ci[0] <= ours.ci[1])
  return (
    <Card title="Same budget, different strategies" subtitle={`Extra visits actually measured on ${fmt(plan.n_customers)} held-out customers the models never saw (95% CI). Contact-everyone shown for reference.`}>
      <div className="space-y-3">
        {rows.map(r => (
          <div key={r.strategy} className="grid grid-cols-[minmax(8rem,14rem)_1fr_8rem] items-center gap-4 text-sm">
            <div className={r.strategy === plan.model ? 'font-semibold text-brand-700' : ''}>
              {r.strategy === plan.model ? 'Incremental (our uplift model)' : STRATEGY_LABEL[r.strategy]}
              <div className="text-xs font-normal text-slate-500">{fmt(r.contacts)} contacts</div>
            </div>
            <IntervalBar value={r.incremental_responses} ci={r.ci} min={lo} max={hi} highlight={r.strategy === plan.model} />
            <div className="num text-right"><span className="font-semibold">{fmt(r.incremental_responses)}</span>
              <div className="text-xs text-slate-500">[{fmt(r.ci[0])}, {fmt(r.ci[1])}]</div></div>
          </div>
        ))}
      </div>
      <div className="mt-4"><Note>
        Best point estimate at this budget: <strong>{best.strategy === plan.model ? 'Incremental' : STRATEGY_LABEL[best.strategy]}</strong>.
        {overlaps ? ' The confidence intervals overlap, so on this test set the differences between strategies are not statistically significant. We report this as measured rather than claiming a win. See the Model lab for the larger cross-validated comparison.' : ' The intervals do not overlap.'}
      </Note></div>
    </Card>
  )
}

function Groups({ plan }: { plan: PlanSummary }) {
  const total = Object.values(plan.groups).reduce((a, b) => a + b, 0) || 1
  const top = Object.entries(plan.groups).sort((a, b) => b[1] - a[1])[0]
  return (
    <Card title="Who is who" subtitle="Customer groups from each customer's estimated effect and its uncertainty">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {Object.entries(plan.groups).map(([g, n]) => (
          <div key={g} className="rounded-lg border border-slate-200 p-3">
            <div className="flex items-center justify-between"><Badge tone={GROUP_TONE[g]}>{GROUP_LABEL[g]}</Badge>
              <span className="num text-lg font-semibold">{fmt(n)}</span></div>
            <p className="mt-2 text-xs text-slate-500">{GROUP_HELP[g]}</p>
          </div>
        ))}
      </div>
      {top && top[1] / total > 0.9 && top[0] === 'persuadable' && (
        <div className="mt-4"><Note>Almost every customer is persuadable here because the men's e-mail raised visits for nearly everyone in this experiment
          (about +7.7 points on average). Groups separate customers more when a message helps some and not others; the ranking in the table below still
          orders customers by how much they gain. Ranges come from model refits and understate total uncertainty.</Note></div>
      )}
    </Card>
  )
}

const FILTERS = [
  { id: 'contacted', label: 'To contact' }, { id: 'all', label: 'All' }, { id: 'persuadable', label: 'Persuadable' },
  { id: 'sure_thing', label: 'Sure thing' }, { id: 'lost_cause', label: 'Lost cause' }, { id: 'sleeping_dog', label: 'Sleeping dog' },
]

function RecommendationTable({ plan }: { plan: PlanSummary }) {
  const [filter, setFilter] = useState('contacted')
  const [page, setPage] = useState(1)
  const [data, setData] = useState<{ total: number; items: Recommendation[] } | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [open, setOpen] = useState<string | null>(null)
  useEffect(() => {
    const group = ['contacted', 'all'].includes(filter) ? undefined : filter
    api.recommendations(plan.id, page, group, filter === 'contacted' ? true : undefined).then(setData).catch(setError)
  }, [plan.id, page, filter])
  const pages = data ? Math.max(1, Math.ceil(data.total / 25)) : 1
  return (
    <Card title="Recommendations" subtitle="Ranked by expected profit. Click a customer to see why.">
      <div className="mb-3 flex flex-wrap gap-1.5">
        {FILTERS.map(f => (
          <button key={f.id} onClick={() => { setFilter(f.id); setPage(1) }}
            className={`rounded-full px-3 py-1 text-xs font-medium ${filter === f.id ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}>{f.label}</button>
        ))}
      </div>
      {error ? <ErrorBox error={error} /> : null}
      {!data ? <Loading /> : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="border-b border-slate-200 text-left text-xs uppercase text-slate-500">
                <th className="py-2 pr-3">Rank</th><th className="py-2 pr-3">Customer</th><th className="py-2 pr-3">Action</th>
                <th className="py-2 pr-3 text-right">Est. extra visit chance [refit range]</th><th className="py-2 pr-3">Group</th></tr></thead>
              <tbody>
                {data.items.map(r => (
                  <tr key={r.customer_ref} onClick={() => setOpen(r.customer_ref)} className="cursor-pointer border-b border-slate-100 hover:bg-slate-50">
                    <td className="num py-2 pr-3 text-slate-500">{r.rank}</td>
                    <td className="py-2 pr-3 font-mono text-xs">{r.customer_ref}</td>
                    <td className="py-2 pr-3">{r.action > 0 ? <Badge tone={r.action === 1 ? 'blue' : 'violet'}>Send {r.action_name.toLowerCase()}</Badge> : <span className="text-slate-400">Don't contact</span>}</td>
                    <td className="num py-2 pr-3 text-right">{pts(r.uplift)}{r.uplift_ci && <span className="ml-1 text-xs text-slate-400">[{pts(r.uplift_ci[0])}, {pts(r.uplift_ci[1])}]</span>}</td>
                    <td className="py-2 pr-3"><Badge tone={GROUP_TONE[r.group]}>{GROUP_LABEL[r.group]}</Badge></td>
                  </tr>
                ))}
                {data.items.length === 0 && <tr><td colSpan={5} className="py-6 text-center text-slate-400">No customers in this view.</td></tr>}
              </tbody>
            </table>
          </div>
          <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
            <span>{fmt(data.total)} customers</span>
            <div className="flex items-center gap-2">
              <button disabled={page <= 1} onClick={() => setPage(p => p - 1)} className="rounded border border-slate-200 px-2 py-1 disabled:opacity-40">Prev</button>
              <span className="num">{page} / {pages}</span>
              <button disabled={page >= pages} onClick={() => setPage(p => p + 1)} className="rounded border border-slate-200 px-2 py-1 disabled:opacity-40">Next</button>
            </div>
          </div>
        </>
      )}
      {open && <CustomerDrawer planId={plan.id} customerRef={open} onClose={() => setOpen(null)} />}
    </Card>
  )
}

const FEATURE_LABEL: Record<string, string> = {
  recency: 'Months since last purchase', history: 'Past spend ($)', mens: "Bought men's items", womens: "Bought women's items",
  zip_code: 'Area', newbie: 'New customer', channel: 'Purchase channel',
}

function CustomerDrawer({ planId, customerRef, onClose }: { planId: number; customerRef: string; onClose: () => void }) {
  const [d, setD] = useState<CustomerDetail | null>(null)
  const [error, setError] = useState<unknown>(null)
  useEffect(() => { api.customer(planId, customerRef).then(setD).catch(setError) }, [planId, customerRef])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  const maxC = d ? Math.max(...d.drivers.map(x => Math.abs(x.contribution)), 1e-9) : 1
  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-slate-900/30" onClick={onClose}>
      <div role="dialog" aria-label={`Customer ${customerRef}`} onClick={e => e.stopPropagation()}
        className="h-full w-full max-w-md overflow-y-auto bg-white p-6 shadow-xl">
        <div className="flex items-center justify-between">
          <h3 className="font-mono text-sm font-semibold">{customerRef}</h3>
          <button onClick={onClose} aria-label="Close" className="rounded p-1 hover:bg-slate-100"><X className="h-4 w-4" /></button>
        </div>
        {error ? <ErrorBox error={error} /> : null}
        {!d ? <Loading /> : (
          <div className="mt-4 space-y-5 text-sm">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={GROUP_TONE[d.group]}>{GROUP_LABEL[d.group]}</Badge>
              {d.action > 0 ? <Badge tone="blue">Recommended: send {d.action_name.toLowerCase()}</Badge> : <Badge>Not contacted in this plan</Badge>}
            </div>
            <div>
              <div className="text-xs font-medium uppercase text-slate-500">Estimated effect of each e-mail on visit chance</div>
              <div className="mt-2 space-y-2">
                {d.arms.map(a => (
                  <div key={a.arm} className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2">
                    <span>{a.name}</span>
                    <span className="num font-semibold">{pts(a.uplift)}{a.ci && <span className="ml-1 text-xs font-normal text-slate-500">[{pts(a.ci[0])}, {pts(a.ci[1])}]</span>}</span>
                  </div>
                ))}
                <div className="text-xs text-slate-500">Chance of visiting with no e-mail: {pct(d.p_control)}</div>
              </div>
            </div>
            <div>
              <div className="text-xs font-medium uppercase text-slate-500">Why: biggest drivers for the {d.explained_arm.toLowerCase()}</div>
              <div className="mt-2 space-y-1.5">
                {d.drivers.map(x => (
                  <div key={x.feature} className="grid grid-cols-[1fr_6rem] items-center gap-2">
                    <span className="truncate" title={x.label}>{x.label}</span>
                    <div className="relative h-3 rounded bg-slate-100">
                      <div className={`absolute top-0 h-3 rounded ${x.contribution >= 0 ? 'left-1/2 bg-emerald-500' : 'right-1/2 bg-rose-400'}`}
                        style={{ width: `${(Math.abs(x.contribution) / maxC) * 50}%` }} />
                    </div>
                  </div>
                ))}
              </div>
              <p className="mt-2 text-xs text-slate-400">Ranges show variation across 20 model refits on resampled data; they understate total uncertainty. SHAP values of a surrogate model (fidelity R² {d.surrogate_fidelity_r2.toFixed(2)} vs the main model on held-out customers). Green raises the effect, red lowers it.</p>
            </div>
            <div>
              <div className="text-xs font-medium uppercase text-slate-500">Customer profile</div>
              <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1">
                {Object.entries(d.features).map(([k, v]) => (
                  <div key={k} className="contents"><dt className="text-slate-500">{FEATURE_LABEL[k] ?? k}</dt>
                    <dd className="num text-right">{typeof v === 'number' && ['mens', 'womens', 'newbie'].includes(k) ? (v ? 'Yes' : 'No') : String(v)}</dd></div>
                ))}
              </dl>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function ApprovalBar({ plan, onApproved }: { plan: PlanSummary; onApproved: (p: PlanSummary) => void }) {
  const cfg = useConfig()
  const [name, setName] = useState('')
  const [key, setKey] = useState(sessionStorage.getItem(KEY_STORE) ?? '')
  const [error, setError] = useState<unknown>(null)
  const [busy, setBusy] = useState(false)
  const approve = async () => {
    setBusy(true); setError(null)
    try { onApproved(await api.approve(plan.id, name.trim(), key)); if (key) sessionStorage.setItem(KEY_STORE, key) } catch (e) { setError(e) } finally { setBusy(false) }
  }
  if (plan.status === 'approved') {
    return (
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm"><CheckCircle2 className="h-5 w-5 text-emerald-600" />
            Approved by <strong>{plan.approved_by}</strong>. The target list can now be exported.</div>
          <a href={api.exportUrl(plan.id)} className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800">
            <Download className="h-4 w-4" />Export {fmt(plan.contacts)} targets (CSV)</a>
        </div>
        {plan.source === 'holdout' && plan.contacts > 0 && <PipelineBar plan={plan} />}
      </Card>
    )
  }
  return (
    <Card title="Human approval" subtitle="Nothing is sent by this app. A person must approve the plan before the target list can be exported, and every approval is logged.">
      <div className={`grid gap-3 md:items-end ${cfg.api_key_required ? 'md:grid-cols-[1fr_1fr_auto]' : 'md:grid-cols-[1fr_auto]'}`}>
        <label className="text-sm font-medium">Approved by
          <input value={name} onChange={e => setName(e.target.value)} placeholder="Your name"
            className="mt-2 h-10 w-full rounded-lg border border-slate-300 px-3 text-sm focus:border-brand-500 focus:outline-none" /></label>
        {cfg.api_key_required && <label className="text-sm font-medium">API key
          <input type="password" value={key} onChange={e => setKey(e.target.value)} placeholder="From your .env file"
            className="mt-2 h-10 w-full rounded-lg border border-slate-300 px-3 text-sm focus:border-brand-500 focus:outline-none" /></label>}
        <button onClick={approve} disabled={busy || !name.trim() || (cfg.api_key_required && !key)}
          className="h-10 rounded-lg bg-emerald-600 px-5 text-sm font-semibold text-white hover:bg-emerald-700 disabled:opacity-50">Approve plan</button>
      </div>
      {error ? <div className="mt-3"><ErrorBox error={error} /></div> : null}
      <p className="mt-3 text-xs text-slate-400">Before sending, make sure every recipient has opted in to marketing messages (DPDP Act 2023, TRAI and e-mail rules).</p>
    </Card>
  )
}

function PipelineBar({ plan }: { plan: PlanSummary }) {
  const go = useGo()
  const [days, setDays] = useState('7')
  const [done, setDone] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const add = async () => {
    setBusy(true); setError(null)
    try { setDone((await api.toPipeline(plan.id, +days)).added) } catch (e) { setError(e) } finally { setBusy(false) }
  }
  return (
    <div className="mt-4 border-t border-slate-100 pt-4 text-sm">
      {done === null ? (
        <div className="flex flex-wrap items-center gap-2">
          <span>After sending, add the {fmt(plan.contacts)} targets to the lead pipeline as e-mailed and schedule follow-ups in</span>
          <select value={days} onChange={e => setDays(e.target.value)} className="h-8 rounded border border-slate-300 bg-white px-2 text-xs">
            {['0', '3', '7', '14'].map(d => <option key={d} value={d}>{d === '0' ? 'today' : `${d} days`}</option>)}</select>
          <Button small tone="secondary" disabled={busy} onClick={add}><Users className="h-3.5 w-3.5" />Add to pipeline</Button>
        </div>
      ) : (
        <div className="flex flex-wrap items-center gap-2 text-emerald-700"><CheckCircle2 className="h-4 w-4" />{fmt(done)} leads updated.
          <button className="font-medium text-brand-700 underline" onClick={() => go('followups')}>Open the follow-up assistant</button></div>
      )}
      {error ? <div className="mt-2"><ErrorBox error={error} /></div> : null}
    </div>
  )
}
