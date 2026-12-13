import { CalendarDays, Download, PenLine, Sparkles, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api, pts, type Audience, type ContentOutput, type Draft, type SocialPost } from '../api'
import { useConfig } from '../config'
import {
  Badge, Button, Card, CopyButton, Empty, ErrorBox, Field, GeneratorBadge, inputCls, Loading, Note, Select, Tabs, TextInput,
} from '../ui'
import { useAsync } from '../useAsync'

export const BUSINESS_KEY = 'incremental.business'
const CONTENT_TYPES = [
  { value: 'email', label: 'Marketing e-mail' }, { value: 'ad', label: 'Ad copy' },
  { value: 'product', label: 'Product description' }, { value: 'blog', label: 'Blog post outline' },
]
const TONES = ['friendly', 'professional', 'playful', 'premium', 'warm and personal'].map(t => ({ value: t, label: t[0].toUpperCase() + t.slice(1) }))
const CHANNELS = ['Instagram', 'Facebook', 'LinkedIn', 'X', 'WhatsApp']

export function useBusiness(): [string, (v: string) => void] {
  const [b, setB] = useState(() => localStorage.getItem(BUSINESS_KEY) || 'Our store')
  return [b, (v: string) => { setB(v); localStorage.setItem(BUSINESS_KEY, v) }]
}

export default function Studio() {
  const [tab, setTab] = useState<'content' | 'social' | 'drafts'>('content')
  const aud = useAsync(() => api.audiences(), [])
  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Content studio</h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-500">Write marketing content and plan social media posts for an audience. Each audience comes with
            what our uplift model learned about it, measured on held-out customers, so the copy starts from evidence.</p>
        </div>
        <Tabs value={tab} onChange={setTab} items={[
          { id: 'content', label: <span className="inline-flex items-center gap-1.5"><PenLine className="h-3.5 w-3.5" />Content assistant</span> },
          { id: 'social', label: <span className="inline-flex items-center gap-1.5"><CalendarDays className="h-3.5 w-3.5" />Social media planner</span> },
          { id: 'drafts', label: 'Saved drafts' },
        ]} />
      </header>
      <AiStatus />
      {aud.error ? <ErrorBox error={aud.error} /> : null}
      {aud.loading ? <Loading /> : aud.data && (
        <>
          {tab === 'content' && <ContentAssistant audiences={aud.data.audiences} />}
          {tab === 'social' && <SocialPlanner audiences={aud.data.audiences} />}
          {tab === 'drafts' && <DraftsLibrary />}
        </>
      )}
    </div>
  )
}

export function AiStatus() {
  const cfg = useConfig()
  return cfg.llm_enabled
    ? <Note>Text is written by <strong>{cfg.provider}</strong> ({cfg.model}). Only your inputs and audience-level figures are sent to it, never customer records. Review every draft before use.</Note>
    : <Note>No AI writing model is connected, so drafts come from built-in templates (labelled as such). To get AI-written drafts, set a free
      OpenAI-compatible model (for example Groq, Google Gemini or a local Ollama) in <code>INCREMENTAL_LLM_BASE_URL</code>, <code>INCREMENTAL_LLM_MODEL</code> and <code>INCREMENTAL_LLM_API_KEY</code>.</Note>
}

function AudiencePicker({ audiences, value, onChange }: { audiences: Audience[]; value: string; onChange: (v: string) => void }) {
  const a = audiences.find(x => x.id === value)
  return (
    <div className="space-y-2">
      <Field label="Audience"><Select value={value} onChange={onChange} options={audiences.map(x => ({ value: x.id, label: x.label }))} /></Field>
      {a && (
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
          <div className="mb-1.5 font-medium text-slate-700">What the model learned about this audience <span className="font-normal text-slate-500">({(a.share * 100).toFixed(0)}% of customers)</span></div>
          <table className="w-full">
            <thead><tr className="text-left text-slate-500"><th className="font-normal">E-mail</th><th className="text-right font-normal">Predicted</th><th className="text-right font-normal">Measured (held-out)</th></tr></thead>
            <tbody>{a.effects.map(e => (
              <tr key={e.arm} className={e.email === a.best_email ? 'font-semibold text-slate-900' : 'text-slate-700'}>
                <td>{e.email}{e.email === a.best_email && ' ★'}</td><td className="num text-right">{pts(e.predicted)}</td>
                <td className="num text-right">{pts(e.observed)} <span className="font-normal text-slate-400">[{pts(e.observed_ci[0])}, {pts(e.observed_ci[1])}]</span></td>
              </tr>))}</tbody>
          </table>
          <div className="mt-1.5 text-slate-500">Effect on the chance of a website visit. ★ = the e-mail the model expects to work best.</div>
        </div>
      )}
    </div>
  )
}

function ContentAssistant({ audiences }: { audiences: Audience[] }) {
  const [business, setBusiness] = useBusiness()
  const [kind, setKind] = useState('email')
  const [product, setProduct] = useState("women's new season collection")
  const [audience, setAudience] = useState('womens_buyers')
  const [goal, setGoal] = useState('bring customers back to the website')
  const [tone, setTone] = useState('friendly')
  const [offer, setOffer] = useState('')
  const [notes, setNotes] = useState('')
  const [result, setResult] = useState<Draft | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const ready = business.trim() && product.trim() && goal.trim()
  const generate = async () => {
    setBusy(true); setError(null)
    try { setResult(await api.generateContent({ kind, business, product, audience, goal, tone, offer: offer || null, notes: notes || null })) }
    catch (e) { setError(e) } finally { setBusy(false) }
  }
  const out = result?.output as ContentOutput | undefined
  const full = out ? [out.title, '', out.body, '', out.cta, out.hashtags.join(' ')].filter(x => x !== undefined).join('\n').trim() : ''
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,26rem)_1fr]">
      <Card title="AI content marketing assistant">
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Content type"><Select value={kind} onChange={setKind} options={CONTENT_TYPES} /></Field>
            <Field label="Tone"><Select value={tone} onChange={setTone} options={TONES} /></Field>
          </div>
          <Field label="Business name"><TextInput value={business} onChange={setBusiness} maxLength={100} /></Field>
          <Field label="Product or collection"><TextInput value={product} onChange={setProduct} maxLength={120} /></Field>
          <AudiencePicker audiences={audiences} value={audience} onChange={setAudience} />
          <Field label="Goal"><TextInput value={goal} onChange={setGoal} maxLength={200} /></Field>
          <Field label="Offer (optional)" hint="Used exactly as written. The assistant never invents discounts or prices.">
            <TextInput value={offer} onChange={setOffer} maxLength={200} placeholder="e.g. Free delivery this week" /></Field>
          <Field label="Notes (optional)">
            <textarea value={notes} onChange={e => setNotes(e.target.value)} maxLength={500} rows={2} className={`${inputCls} h-auto py-2`} /></Field>
          <Button onClick={generate} disabled={busy || !ready}><Sparkles className="h-4 w-4" />{busy ? 'Writing…' : 'Generate'}</Button>
          {error ? <ErrorBox error={error} /> : null}
        </div>
      </Card>
      <Card title="Draft" action={out && <CopyButton text={full} label="Copy all" />}>
        {!result || !out ? <Empty>Fill in the form and press Generate. Drafts are saved automatically.</Empty> : (
          <div className="space-y-4 text-sm">
            <GeneratorBadge generator={result.generator} />
            <div><div className="text-xs uppercase text-slate-500">{kind === 'email' ? 'Subject line' : 'Headline'}</div>
              <div className="text-lg font-semibold text-slate-900">{out.title}</div></div>
            {out.variants.length > 0 && <div><div className="text-xs uppercase text-slate-500">Alternatives</div>
              <ul className="mt-1 list-disc pl-5 text-slate-700">{out.variants.map(v => <li key={v}>{v}</li>)}</ul></div>}
            <div className="whitespace-pre-line rounded-lg border border-slate-200 bg-slate-50 p-4 leading-relaxed text-slate-800">{out.body}</div>
            {out.cta && <div><span className="text-xs uppercase text-slate-500">Call to action </span><Badge tone="blue">{out.cta}</Badge></div>}
            {out.hashtags.length > 0 && <div className="text-brand-700">{out.hashtags.join(' ')}</div>}
            <p className="text-xs text-slate-400">Review before use. Send marketing e-mail only to customers who opted in (DPDP Act 2023, TRAI and e-mail rules).</p>
          </div>
        )}
      </Card>
    </div>
  )
}

function nextMonday() {
  const d = new Date(); d.setDate(d.getDate() + 1)
  d.setDate(d.getDate() + ((8 - d.getDay()) % 7))
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

function SocialPlanner({ audiences }: { audiences: Audience[] }) {
  const [business, setBusiness] = useBusiness()
  const [theme, setTheme] = useState('new season collection')
  const [audience, setAudience] = useState('womens_buyers')
  const [tone, setTone] = useState('friendly')
  const [offer, setOffer] = useState('')
  const [start, setStart] = useState(nextMonday())
  const [weeks, setWeeks] = useState('2')
  const [perWeek, setPerWeek] = useState('3')
  const [channels, setChannels] = useState<string[]>(['Instagram', 'Facebook'])
  const [result, setResult] = useState<Draft | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const generate = async () => {
    setBusy(true); setError(null)
    try {
      setResult(await api.socialPlan({ business, theme, audience, tone, offer: offer || null, start_date: start || null,
        weeks: +weeks, posts_per_week: +perWeek, channels }))
    } catch (e) { setError(e) } finally { setBusy(false) }
  }
  const posts = (result?.output.posts as SocialPost[] | undefined) ?? []
  return (
    <div className="space-y-6">
      <Card title="Social media content planner" subtitle="Builds a posting calendar across your channels, rotating content pillars, with a caption for every post.">
        <div className="grid gap-4 md:grid-cols-3">
          <Field label="Business name"><TextInput value={business} onChange={setBusiness} maxLength={100} /></Field>
          <Field label="Theme or product"><TextInput value={theme} onChange={setTheme} maxLength={120} /></Field>
          <Field label="Tone"><Select value={tone} onChange={setTone} options={TONES} /></Field>
          <Field label="Start (plans whole weeks from a Monday)"><input type="date" value={start} onChange={e => setStart(e.target.value)} className={inputCls} /></Field>
          <Field label="Length"><Select value={weeks} onChange={setWeeks} options={[1, 2, 3, 4].map(n => ({ value: String(n), label: `${n} week${n > 1 ? 's' : ''}` }))} /></Field>
          <Field label="Posts per week"><Select value={perWeek} onChange={setPerWeek} options={[1, 2, 3, 4, 5, 6, 7].map(n => ({ value: String(n), label: String(n) }))} /></Field>
          <div className="md:col-span-2"><AudiencePicker audiences={audiences} value={audience} onChange={setAudience} /></div>
          <div className="space-y-3">
            <fieldset><legend className="text-sm font-medium text-slate-700">Channels</legend>
              <div className="mt-1.5 flex flex-wrap gap-2">{CHANNELS.map(c => (
                <label key={c} className={`cursor-pointer rounded-full border px-3 py-1 text-xs ${channels.includes(c) ? 'border-brand-500 bg-brand-50 text-brand-700' : 'border-slate-300 text-slate-600'}`}>
                  <input type="checkbox" className="sr-only" checked={channels.includes(c)}
                    onChange={() => setChannels(cs => cs.includes(c) ? cs.filter(x => x !== c) : [...cs, c])} />{c}</label>))}
              </div></fieldset>
            <Field label="Offer (optional)"><TextInput value={offer} onChange={setOffer} maxLength={200} /></Field>
          </div>
        </div>
        <div className="mt-4 flex items-center gap-3">
          <Button onClick={generate} disabled={busy || !channels.length || !business.trim() || !theme.trim()}><Sparkles className="h-4 w-4" />{busy ? 'Planning…' : 'Plan posts'}</Button>
          {!channels.length && <span className="text-xs text-rose-600">Pick at least one channel.</span>}
        </div>
        {error ? <div className="mt-3"><ErrorBox error={error} /></div> : null}
      </Card>
      {result && <SocialCalendar posts={posts} generator={result.generator} note={String(result.output.note ?? '')} />}
    </div>
  )
}

/** Show a YYYY-MM-DD date without time-zone shifts. */
function localDate(iso: string, weekStart = false) {
  const [y, m, d] = iso.split('-').map(Number)
  const dt = new Date(y, m - 1, d)
  if (weekStart) dt.setDate(dt.getDate() - ((dt.getDay() + 6) % 7))
  return dt.toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
}

function toCsv(posts: SocialPost[]) {
  const esc = (v: string) => `"${v.replace(/"/g, '""')}"`
  return ['date,weekday,time,channel,format,pillar,caption,hashtags',
    ...posts.map(p => [p.date, p.weekday, p.time, p.channel, p.format, p.pillar, p.caption, p.hashtags.join(' ')].map(esc).join(','))].join('\n')
}

export function SocialCalendar({ posts, generator, note }: { posts: SocialPost[]; generator: string; note: string }) {
  const weeks = useMemo(() => {
    const m = new Map<number, SocialPost[]>()
    posts.forEach(p => m.set(p.week, [...(m.get(p.week) ?? []), p]))
    return [...m.entries()].sort((a, b) => a[0] - b[0])
  }, [posts])
  const download = () => {
    const url = URL.createObjectURL(new Blob([toCsv(posts)], { type: 'text/csv' }))
    const a = document.createElement('a'); a.href = url; a.download = 'social_plan.csv'; a.click(); URL.revokeObjectURL(url)
  }
  return (
    <Card title={`${posts.length} planned posts`} action={<Button small tone="secondary" onClick={download}><Download className="h-3.5 w-3.5" />CSV</Button>}>
      <div className="mb-4"><GeneratorBadge generator={generator} /></div>
      <div className="space-y-5">
        {weeks.map(([week, ps]) => (
          <div key={week}>
            <div className="mb-2 text-xs font-semibold uppercase text-slate-500">Week {week} · from {localDate(ps[0].date, true)}</div>
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {ps.map(p => (
                <div key={p.date + p.channel} className="rounded-lg border border-slate-200 p-3 text-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium">{p.weekday} {localDate(p.date)} · {p.time}</span>
                    <Badge tone="blue">{p.channel}</Badge>
                  </div>
                  <div className="mt-1 text-xs text-slate-500">{p.pillar} · {p.format}</div>
                  <p className="mt-2 whitespace-pre-line text-slate-700">{p.caption}</p>
                  {p.hashtags.length > 0 && <div className="mt-1 text-xs text-brand-700">{p.hashtags.join(' ')}</div>}
                  <div className="mt-2"><CopyButton text={`${p.caption}\n\n${p.hashtags.join(' ')}`} /></div>
                </div>))}
            </div>
          </div>))}
      </div>
      {note && <div className="mt-4"><Note>{note}</Note></div>}
    </Card>
  )
}

const KIND_LABEL: Record<string, string> = {
  email: 'Marketing e-mail', ad: 'Ad copy', product: 'Product description', blog: 'Blog outline', social_plan: 'Social media plan', follow_up: 'Follow-up e-mail',
}

function DraftsLibrary() {
  const [kind, setKind] = useState('')
  const [items, setItems] = useState<Draft[] | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [open, setOpen] = useState<number | null>(null)
  const load = () => { setError(null); api.drafts(kind || undefined).then(setItems).catch(setError) }
  useEffect(load, [kind]) // eslint-disable-line react-hooks/exhaustive-deps
  const remove = async (id: number) => { try { await api.deleteDraft(id); load() } catch (e) { setError(e) } }
  return (
    <Card title="Saved drafts" action={<div className="w-48"><Select value={kind} onChange={setKind}
      options={[{ value: '', label: 'All kinds' }, ...Object.entries(KIND_LABEL).map(([value, label]) => ({ value, label }))]} /></div>}>
      {error ? <ErrorBox error={error} /> : null}
      {!items ? <Loading /> : items.length === 0 ? <Empty>No drafts yet.</Empty> : (
        <ul className="divide-y divide-slate-100">
          {items.map(d => (
            <li key={d.id} className="py-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <button onClick={() => setOpen(open === d.id ? null : d.id)} className="text-left">
                  <div className="text-sm font-medium text-slate-900">{d.title}</div>
                  <div className="text-xs text-slate-500">{KIND_LABEL[d.kind] ?? d.kind} · {new Date(d.created_at).toLocaleString()}</div>
                </button>
                <div className="flex items-center gap-2"><GeneratorBadge generator={d.generator} />
                  <button onClick={() => remove(d.id)} aria-label="Delete draft" className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"><Trash2 className="h-4 w-4" /></button></div>
              </div>
              {open === d.id && <DraftBody d={d} />}
            </li>))}
        </ul>
      )}
    </Card>
  )
}

function DraftBody({ d }: { d: Draft }) {
  if (d.kind === 'social_plan') return <div className="mt-3"><SocialCalendar posts={d.output.posts as SocialPost[]} generator={d.generator} note="" /></div>
  const o = d.output as Record<string, unknown>
  const text = [o.title ?? o.subject, o.body, o.cta, Array.isArray(o.hashtags) ? (o.hashtags as string[]).join(' ') : ''].filter(Boolean).join('\n\n')
  return (
    <div className="mt-3 space-y-2 rounded-lg bg-slate-50 p-3 text-sm">
      <div className="flex justify-end"><CopyButton text={String(text)} /></div>
      <p className="whitespace-pre-line text-slate-700">{String(text)}</p>
    </div>
  )
}
