import { Search } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, fmt, GROUP_LABEL, pct, pts, STATUS_LABEL, type Lead, type LeadDetail, type LeadUpdate, type LeadsMeta } from '../api'
import {
  Badge, Button, Card, Drawer, Empty, ErrorBox, Field, GROUP_TONE, inputCls, Loading, Note, Select, STATUS_TONE, TIER_TONE,
} from '../ui'
import { useAsync } from '../useAsync'

export default function Leads() {
  const meta = useAsync(() => api.leadsMeta(), [])
  const [page, setPage] = useState(1)
  const [status, setStatus] = useState('')
  const [tier, setTier] = useState('')
  const [q, setQ] = useState('')
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState('uplift')
  const [data, setData] = useState<{ total: number; items: Lead[] } | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [open, setOpen] = useState<string | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [reload, setReload] = useState(0)

  useEffect(() => { const t = setTimeout(() => { setQuery(q); setPage(1) }, 300); return () => clearTimeout(t) }, [q])
  useEffect(() => {
    setError(null)
    api.leads({ page, status: status || undefined, tier: tier || undefined, q: query || undefined, sort }).then(setData).catch(setError)
  }, [page, status, tier, query, sort, reload])

  const pages = data ? Math.max(1, Math.ceil(data.total / 25)) : 1
  const toggle = (ref: string) => setSelected(s => { const n = new Set(s); if (n.has(ref)) n.delete(ref); else n.add(ref); return n })
  const allOnPage = data ? data.items.every(l => selected.has(l.customer_ref)) && data.items.length > 0 : false

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Leads</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-500">Every lead is scored by the models: how likely they are to respond if e-mailed, and how much
          <strong> extra</strong> response an e-mail would cause. Priority tiers rank leads by that extra response, not by who would respond anyway.</p>
      </header>

      {meta.data && <TierCards meta={meta.data} active={tier} onPick={t => { setTier(t === tier ? '' : t); setPage(1) }} />}

      <Card>
        <div className="grid gap-3 md:grid-cols-[1fr_12rem_12rem]">
          <label className="relative block">
            <span className="sr-only">Search by customer reference</span>
            <Search className="pointer-events-none absolute left-3 top-1/2 mt-0.5 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input value={q} onChange={e => setQ(e.target.value)} placeholder="Search customer ref, e.g. C0022663" className={`${inputCls} pl-9`} />
          </label>
          <Select value={status} onChange={v => { setStatus(v); setPage(1) }}
            options={[{ value: '', label: 'Any status' }, ...(meta.data?.statuses ?? []).map(s => ({ value: s, label: STATUS_LABEL[s] }))]} />
          <Select value={sort} onChange={v => { setSort(v); setPage(1) }}
            options={[{ value: 'uplift', label: 'Sort: extra response' }, { value: 'response', label: 'Sort: response chance' }, { value: 'ref', label: 'Sort: customer ref' }]} />
        </div>

        {selected.size > 0 && <BulkBar refs={[...selected]} emails={meta.data?.emails ?? []} onDone={() => { setSelected(new Set()); setReload(r => r + 1) }} />}

        <div className="mt-4">
          {error ? <ErrorBox error={error} /> : null}
          {!data ? <Loading /> : data.items.length === 0 ? <Empty>No leads match these filters.</Empty> : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="border-b border-slate-200 text-left text-xs uppercase text-slate-500">
                  <th className="py-2 pr-2"><input type="checkbox" aria-label="Select all on this page" checked={allOnPage}
                    onChange={() => setSelected(s => { const n = new Set(s); data.items.forEach(l => allOnPage ? n.delete(l.customer_ref) : n.add(l.customer_ref)); return n })} /></th>
                  <th className="py-2 pr-3">Lead</th><th className="py-2 pr-3">Tier</th>
                  <th className="py-2 pr-3 text-right">Response chance</th><th className="py-2 pr-3 text-right">Extra response</th>
                  <th className="py-2 pr-3">Status</th><th className="py-2 pr-3">Next best action</th></tr></thead>
                <tbody>{data.items.map(l => (
                  <tr key={l.customer_ref} className="cursor-pointer border-b border-slate-100 hover:bg-slate-50" onClick={() => setOpen(l.customer_ref)}>
                    <td className="py-2 pr-2" onClick={e => e.stopPropagation()}>
                      <input type="checkbox" aria-label={`Select ${l.customer_ref}`} checked={selected.has(l.customer_ref)} onChange={() => toggle(l.customer_ref)} /></td>
                    <td className="py-2 pr-3 font-mono text-xs">{l.customer_ref}</td>
                    <td className="py-2 pr-3"><Badge tone={TIER_TONE[l.tier]}>Tier {l.tier}</Badge></td>
                    <td className="num py-2 pr-3 text-right">{pct(l.response_score)}</td>
                    <td className="num py-2 pr-3 text-right">{pts(l.uplift)}</td>
                    <td className="py-2 pr-3"><Badge tone={STATUS_TONE[l.status]}>{STATUS_LABEL[l.status]}</Badge></td>
                    <td className="py-2 pr-3 text-xs text-slate-600">{l.next_action.label}</td>
                  </tr>))}
                </tbody>
              </table>
            </div>
          )}
          {data && (
            <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
              <span>{fmt(data.total)} leads{selected.size ? ` · ${fmt(selected.size)} selected` : ''}</span>
              <div className="flex items-center gap-2">
                <button disabled={page <= 1} onClick={() => setPage(p => p - 1)} className="rounded border border-slate-200 px-2 py-1 disabled:opacity-40">Prev</button>
                <span className="num">{page} / {pages}</span>
                <button disabled={page >= pages} onClick={() => setPage(p => p + 1)} className="rounded border border-slate-200 px-2 py-1 disabled:opacity-40">Next</button>
              </div>
            </div>
          )}
        </div>
        {meta.data && <div className="mt-4"><Note>{meta.data.note} Response chance = chance of a website visit if sent the best e-mail.
          Extra response = how much that e-mail raises it (the uplift). Both come from models tested on customers they never saw.</Note></div>}
      </Card>
      {open && <LeadDrawer customerRef={open} onClose={() => setOpen(null)} onChanged={() => setReload(r => r + 1)} />}
    </div>
  )
}

function TierCards({ meta, active, onPick }: { meta: LeadsMeta; active: string; onPick: (t: string) => void }) {
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {(['A', 'B', 'C', 'D'] as const).map(t => (
        <button key={t} onClick={() => onPick(t)} aria-pressed={active === t}
          className={`card p-4 text-left transition ${active === t ? 'ring-2 ring-brand-500' : 'hover:border-slate-300'}`}>
          <div className="flex items-center justify-between"><Badge tone={TIER_TONE[t]}>Tier {t}</Badge>
            <span className="num text-lg font-semibold">{fmt(meta.tier_counts[t] ?? 0)}</span></div>
          <p className="mt-2 text-xs text-slate-500">{meta.tiers[t]}</p>
        </button>
      ))}
    </div>
  )
}

function BulkBar({ refs, emails, onDone }: { refs: string[]; emails: string[]; onDone: () => void }) {
  const [email, setEmail] = useState('1')
  const [days, setDays] = useState('7')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const run = async (u: LeadUpdate) => {
    setBusy(true); setError(null)
    try { await api.bulkLeads(refs, u); onDone() } catch (e) { setError(e) } finally { setBusy(false) }
  }
  return (
    <div className="mt-4 rounded-lg border border-brand-100 bg-brand-50 p-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <strong>{fmt(refs.length)} selected:</strong>
        <span>mark as e-mailed with</span>
        <select value={email} onChange={e => setEmail(e.target.value)} className="h-8 rounded border border-slate-300 bg-white px-2 text-xs">
          {emails.map((e, i) => <option key={e} value={i + 1}>{e}</option>)}</select>
        <span>and follow up in</span>
        <select value={days} onChange={e => setDays(e.target.value)} className="h-8 rounded border border-slate-300 bg-white px-2 text-xs">
          {['0', '3', '7', '14'].map(d => <option key={d} value={d}>{d === '0' ? 'today' : `${d} days`}</option>)}</select>
        <Button small disabled={busy} onClick={() => run({ contacted_with: +email, follow_up_in_days: +days })}>Apply</Button>
        <span className="mx-1 text-slate-300">|</span>
        <Button small tone="secondary" disabled={busy} onClick={() => run({ status: 'lost' })}>Mark lost</Button>
      </div>
      {error ? <div className="mt-2"><ErrorBox error={error} /></div> : null}
    </div>
  )
}

const FEATURE_LABEL: Record<string, string> = {
  recency: 'Months since last purchase', history: 'Past spend ($)', mens: "Bought men's items", womens: "Bought women's items",
  zip_code: 'Area', newbie: 'New customer', channel: 'Purchase channel',
}

export function featureValue(k: string, v: number | string) {
  if (typeof v === 'number' && ['mens', 'womens', 'newbie'].includes(k)) return v ? 'Yes' : 'No'
  if (k === 'zip_code' && v === 'Surburban') return 'Suburban'
  if (k === 'history' && typeof v === 'number') return `$${v.toFixed(2)}`
  return String(v)
}

export function LeadDrawer({ customerRef, onClose, onChanged }: { customerRef: string; onClose: () => void; onChanged?: () => void }) {
  const [d, setD] = useState<LeadDetail | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [note, setNote] = useState('')
  const [owner, setOwner] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => { api.lead(customerRef).then(x => { setD(x); setOwner(x.owner ?? '') }).catch(setError) }, [customerRef])
  const update = async (u: LeadUpdate) => {
    setBusy(true); setError(null)
    try { const x = await api.updateLead(customerRef, u); setD(x); setNote(''); onChanged?.() } catch (e) { setError(e) } finally { setBusy(false) }
  }
  const maxC = d ? Math.max(...d.drivers.map(x => Math.abs(x.contribution)), 1e-9) : 1
  return (
    <Drawer title={<span className="font-mono">{customerRef}</span>} onClose={onClose}>
      {error ? <div className="mt-3"><ErrorBox error={error} /></div> : null}
      {!d ? <Loading /> : (
        <div className="mt-4 space-y-5 text-sm">
          <div className="flex flex-wrap gap-2">
            <Badge tone={TIER_TONE[d.tier]}>Tier {d.tier}</Badge><Badge tone={GROUP_TONE[d.group]}>{GROUP_LABEL[d.group]}</Badge>
            <Badge tone={STATUS_TONE[d.status]}>{STATUS_LABEL[d.status]}</Badge>
          </div>
          <div className="rounded-lg border border-brand-100 bg-brand-50 p-3">
            <div className="text-xs font-medium uppercase text-brand-700">Next best action</div>
            <div className="mt-1 font-medium text-slate-900">{d.next_action.label}</div>
            {d.next_action.action === 'send' && d.next_action.arm && (
              <div className="mt-2"><Button small disabled={busy} onClick={() => update({ contacted_with: d.next_action.arm!, follow_up_in_days: 7 })}>
                Mark as sent · follow up in 7 days</Button></div>)}
          </div>
          <div>
            <div className="text-xs font-medium uppercase text-slate-500">AI lead score</div>
            <div className="mt-2 space-y-2">
              <div className="flex justify-between rounded-lg bg-slate-50 px-3 py-2"><span>Chance of a visit with no e-mail</span><span className="num font-semibold">{pct(d.p_control)}</span></div>
              {d.arms.map(a => (
                <div key={a.arm} className="rounded-lg bg-slate-50 px-3 py-2">
                  <div className="flex justify-between"><span>{a.name}</span><span className="num font-semibold">{pct(a.p_response)}</span></div>
                  <div className="num text-xs text-slate-500">effect {pts(a.uplift)}{a.ci && ` [${pts(a.ci[0])}, ${pts(a.ci[1])}]`}</div>
                </div>))}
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
                </div>))}
            </div>
            <p className="mt-2 text-xs text-slate-400">SHAP values of a surrogate model (fidelity R² {d.surrogate_fidelity_r2.toFixed(2)}). Green raises the e-mail's effect, red lowers it. Ranges show variation across 20 model refits and understate total uncertainty.</p>
          </div>
          <div className="space-y-3 border-t border-slate-100 pt-4">
            <div className="text-xs font-medium uppercase text-slate-500">Manage lead</div>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Status">
                <select value={d.status} disabled={busy} onChange={e => update({ status: e.target.value })} className={inputCls}>
                  {Object.entries(STATUS_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></Field>
              <Field label="Owner">
                <input value={owner} onChange={e => setOwner(e.target.value)} onBlur={() => owner !== (d.owner ?? '') && update({ owner })}
                  placeholder="Unassigned" maxLength={100} className={inputCls} /></Field>
            </div>
            <div className="flex gap-2">
              <input value={note} onChange={e => setNote(e.target.value)} placeholder="Add a note" maxLength={1000} className={inputCls} />
              <div className="mt-1.5"><Button disabled={busy || !note.trim()} onClick={() => update({ note })}>Add</Button></div>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">Schedule follow-up:
              {[0, 3, 7, 14].map(n => <Button key={n} small tone="secondary" disabled={busy} onClick={() => update({ follow_up_in_days: n })}>{n === 0 ? 'Today' : `${n} days`}</Button>)}
            </div>
            {d.next_follow_up && <div className="text-xs text-slate-500">Next follow-up: {new Date(d.next_follow_up).toLocaleDateString()} · {d.follow_ups_sent} sent</div>}
          </div>
          <div>
            <div className="text-xs font-medium uppercase text-slate-500">Activity</div>
            {d.events.length === 0 ? <p className="mt-2 text-xs text-slate-400">No activity yet.</p> : (
              <ol className="mt-2 space-y-2 border-l border-slate-200 pl-3">
                {d.events.map((e, i) => <li key={i} className="text-xs"><div className="text-slate-400">{new Date(e.at).toLocaleString()}</div><div className="text-slate-700">{e.text}</div></li>)}
              </ol>)}
          </div>
          <div>
            <div className="text-xs font-medium uppercase text-slate-500">Customer profile</div>
            <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1">
              {Object.entries(d.features).map(([k, v]) => (
                <div key={k} className="contents"><dt className="text-slate-500">{FEATURE_LABEL[k] ?? k}</dt><dd className="num text-right">{featureValue(k, v)}</dd></div>))}
            </dl>
          </div>
        </div>
      )}
    </Drawer>
  )
}
