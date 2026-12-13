import { CheckCircle2, MailPlus, OctagonX, Sparkles } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { api, fmt, pts, STATUS_LABEL, type FollowUps as FU, type Lead } from '../api'
import { useGo } from '../config'
import { Badge, Button, Card, CopyButton, Empty, ErrorBox, GeneratorBadge, Loading, Note, STATUS_TONE, Tabs, TIER_TONE } from '../ui'
import { LeadDrawer } from './Leads'

const BUSINESS_KEY = 'incremental.business'

export default function FollowUps() {
  const go = useGo()
  const [when, setWhen] = useState<'due' | 'upcoming'>('due')
  const [data, setData] = useState<FU | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [open, setOpen] = useState<string | null>(null)
  const load = useCallback(() => { setError(null); api.followUps(when).then(setData).catch(setError) }, [when])
  useEffect(() => { load() }, [load])

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Follow-up assistant</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-500">Leads who were e-mailed and have not responded come back here when their follow-up is due.
          For each one the assistant recommends the next step from the uplift model (another e-mail, a reminder, or stop) and drafts the message.
          Nothing is sent automatically.</p>
      </header>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Tabs value={when} onChange={setWhen} items={[
          { id: 'due', label: <>Due now <span className="num ml-1 text-slate-500">{data ? fmt(data.counts.due) : ''}</span></> },
          { id: 'upcoming', label: <>Upcoming <span className="num ml-1 text-slate-500">{data ? fmt(data.counts.upcoming) : ''}</span></> },
        ]} />
      </div>
      {error ? <ErrorBox error={error} /> : null}
      {!data ? <Loading /> : data.items.length === 0 ? (
        <Empty>
          {when === 'due' ? 'No follow-ups are due.' : 'No upcoming follow-ups.'} Follow-ups are scheduled when you mark leads as e-mailed:
          approve a plan in the <button className="font-medium text-brand-700 underline" onClick={() => go('planner')}>Campaign planner</button> and add its
          targets to the pipeline, or select leads on the <button className="font-medium text-brand-700 underline" onClick={() => go('leads')}>Leads</button> page.
        </Empty>
      ) : (
        <div className="space-y-3">
          {data.items.slice(0, 50).map(l => <FollowUpCard key={l.customer_ref} lead={l} onOpen={() => setOpen(l.customer_ref)} onDone={load} />)}
          {data.items.length > 50 && <p className="text-xs text-slate-500">Showing the first 50 of {fmt(data.items.length)}{data.items.length >= 500 ? '+' : ''}, oldest first.</p>}
        </div>
      )}
      {data && <Note>{data.note} At most {data.max_follow_ups} follow-ups per lead.</Note>}
      {open && <LeadDrawer customerRef={open} onClose={() => setOpen(null)} onChanged={load} />}
    </div>
  )
}

const ago = (d?: number | null) => (!d ? 'today' : d === 1 ? 'yesterday' : `${d} days ago`)

function FollowUpCard({ lead, onOpen, onDone }: { lead: Lead; onOpen: () => void; onDone: () => void }) {
  const [draft, setDraft] = useState<{ subject: string; body: string; generator: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const act = lead.next_action
  const canSend = act.action === 'follow_up'
  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true); setError(null)
    try { await fn(); onDone() } catch (e) { setError(e) } finally { setBusy(false) }
  }
  const makeDraft = async () => {
    setBusy(true); setError(null)
    try {
      const r = await api.followUpDraft(lead.customer_ref, localStorage.getItem(BUSINESS_KEY) || 'Our store', 'friendly')
      setDraft({ ...r.output, generator: r.generator })
    } catch (e) { setError(e) } finally { setBusy(false) }
  }
  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <button onClick={onOpen} className="font-mono text-sm font-semibold text-brand-700 hover:underline">{lead.customer_ref}</button>
            <Badge tone={TIER_TONE[lead.tier]}>Tier {lead.tier}</Badge><Badge tone={STATUS_TONE[lead.status]}>{STATUS_LABEL[lead.status]}</Badge>
            <span className="text-xs text-slate-500">e-mailed {ago(lead.days_since_contact)} · {lead.follow_ups_sent} follow-up{lead.follow_ups_sent === 1 ? '' : 's'} sent</span>
          </div>
          <div className="text-sm"><span className="text-slate-500">Recommended: </span><strong>{act.label}</strong>
            <span className="ml-2 text-xs text-slate-500">(first e-mail effect {pts(lead.uplift)})</span></div>
        </div>
        <div className="flex flex-wrap gap-2">
          {canSend && <Button small tone="secondary" disabled={busy} onClick={makeDraft}><Sparkles className="h-3.5 w-3.5" />Draft message</Button>}
          {canSend && <Button small disabled={busy} onClick={() => run(() => api.followUpDone(lead.customer_ref, 'sent', act.arm))}><MailPlus className="h-3.5 w-3.5" />Mark sent</Button>}
          <Button small tone="good" disabled={busy} onClick={() => run(() => api.followUpDone(lead.customer_ref, 'responded'))}><CheckCircle2 className="h-3.5 w-3.5" />Responded</Button>
          <Button small tone="danger" disabled={busy} onClick={() => run(() => api.followUpDone(lead.customer_ref, 'stop'))}><OctagonX className="h-3.5 w-3.5" />Stop</Button>
        </div>
      </div>
      {error ? <div className="mt-3"><ErrorBox error={error} /></div> : null}
      {draft && (
        <div className="mt-4 space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2"><GeneratorBadge generator={draft.generator} />
            <CopyButton text={`Subject: ${draft.subject}\n\n${draft.body}`} label="Copy e-mail" /></div>
          <div><span className="text-xs uppercase text-slate-500">Subject </span><strong>{draft.subject}</strong></div>
          <p className="whitespace-pre-line text-slate-700">{draft.body}</p>
        </div>
      )}
    </Card>
  )
}
