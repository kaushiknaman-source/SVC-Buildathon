import { AlertTriangle, Check, Copy, Info, Loader2, X } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'

export function Card({ title, subtitle, action, children, className = '' }: {
  title?: ReactNode; subtitle?: ReactNode; action?: ReactNode; children: ReactNode; className?: string
}) {
  return (
    <section className={`card p-5 ${className}`}>
      {(title || action) && (
        <header className="mb-4 flex items-start justify-between gap-4">
          <div>
            {title && <h2 className="text-base font-semibold text-slate-900">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-sm text-slate-500">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, sub, tone = 'default' }: {
  label: string; value: ReactNode; sub?: ReactNode; tone?: 'default' | 'good' | 'bad' | 'brand'
}) {
  const color = { default: 'text-slate-900', good: 'text-emerald-600', bad: 'text-rose-600', brand: 'text-brand-600' }[tone]
  return (
    <div className="card p-4">
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</div>
      <div className={`num mt-1 text-2xl font-semibold ${color}`}>{value}</div>
      {sub && <div className="mt-1 text-xs text-slate-500">{sub}</div>}
    </div>
  )
}

export function Badge({ children, tone = 'slate' }: { children: ReactNode; tone?: 'slate' | 'green' | 'amber' | 'rose' | 'blue' | 'violet' }) {
  const map = {
    slate: 'bg-slate-100 text-slate-700', green: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
    amber: 'bg-amber-50 text-amber-800 ring-amber-200', rose: 'bg-rose-50 text-rose-700 ring-rose-200',
    blue: 'bg-brand-50 text-brand-700 ring-brand-100', violet: 'bg-violet-50 text-violet-700 ring-violet-200',
  }
  return <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset ring-transparent ${map[tone]}`}>{children}</span>
}

export const GROUP_TONE: Record<string, 'green' | 'blue' | 'slate' | 'rose'> = {
  persuadable: 'green', sure_thing: 'blue', lost_cause: 'slate', sleeping_dog: 'rose',
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return <div className="flex items-center gap-2 p-6 text-sm text-slate-500"><Loader2 className="h-4 w-4 animate-spin" />{label}</div>
}

export function ErrorBox({ error }: { error: unknown }) {
  const msg = error instanceof Error ? error.message : String(error)
  return (
    <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> <span>{msg}</span>
    </div>
  )
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs leading-relaxed text-slate-600">
      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" /><div>{children}</div>
    </div>
  )
}

/** Horizontal interval bar: point estimate with CI on a shared scale. */
export function IntervalBar({ value, ci, min, max, highlight }: { value: number; ci: [number, number]; min: number; max: number; highlight?: boolean }) {
  const span = max - min || 1
  const x = (v: number) => `${((Math.min(Math.max(v, min), max) - min) / span) * 100}%`
  return (
    <div className="relative h-6 w-full">
      {min < 0 && max > 0 && <div className="absolute inset-y-0 w-px bg-slate-300" style={{ left: x(0) }} />}
      <div className={`absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full ${highlight ? 'bg-brand-200' : 'bg-slate-200'}`}
        style={{ left: x(ci[0]), width: `calc(${x(ci[1])} - ${x(ci[0])})` }} />
      <div className={`absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow ${highlight ? 'bg-brand-600' : 'bg-slate-500'}`}
        style={{ left: x(value) }} />
    </div>
  )
}

export const TIER_TONE: Record<string, 'green' | 'blue' | 'slate' | 'rose'> = { A: 'green', B: 'blue', C: 'slate', D: 'rose' }
export const STATUS_TONE: Record<string, 'slate' | 'blue' | 'green' | 'amber' | 'rose' | 'violet'> = {
  new: 'slate', contacted: 'blue', responded: 'green', converted: 'violet', unsubscribed: 'rose', lost: 'amber',
}

/** Says honestly where generated text came from. */
export function GeneratorBadge({ generator }: { generator: string }) {
  if (generator.startsWith('llm:')) return <Badge tone="violet">Written by AI model · {generator.slice(4)}</Badge>
  return <Badge tone="amber">{generator === 'template' ? 'Template draft (no AI model connected)' : `Template draft · ${generator.replace(/^template \(|\)$/g, '')}`}</Badge>
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  return (
    <button type="button" onClick={() => { navigator.clipboard?.writeText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1500) }) }}
      className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs text-slate-600 hover:bg-slate-50">
      {done ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}{done ? 'Copied' : label}
    </button>
  )
}

export function Tabs<T extends string>({ value, onChange, items }: { value: T; onChange: (v: T) => void; items: { id: T; label: ReactNode }[] }) {
  return (
    <div role="tablist" className="inline-flex flex-wrap gap-1 rounded-lg bg-slate-100 p-1 text-sm">
      {items.map(i => (
        <button key={i.id} role="tab" aria-selected={value === i.id} onClick={() => onChange(i.id)}
          className={`rounded-md px-3 py-1.5 ${value === i.id ? 'bg-white font-medium text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'}`}>{i.label}</button>
      ))}
    </div>
  )
}

export const inputCls = 'mt-1.5 h-10 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-100'

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <label className="block text-sm font-medium text-slate-700">{label}{children}
      {hint && <span className="mt-1 block text-xs font-normal text-slate-500">{hint}</span>}
    </label>
  )
}

export function TextInput({ value, onChange, ...rest }: { value: string; onChange: (v: string) => void; placeholder?: string; maxLength?: number; type?: string }) {
  return <input value={value} onChange={e => onChange(e.target.value)} className={inputCls} {...rest} />
}

/** Number input that lets the field be cleared while typing; only valid numbers reach the parent. */
export function NumberInput({ value, onChange, min, max, step }: { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  const [text, setText] = useState(String(value))
  useEffect(() => { if (Number(text) !== value) setText(String(value)) }, [value]) // eslint-disable-line react-hooks/exhaustive-deps
  const commit = (t: string) => {
    const v = Number(t)
    if (t.trim() !== '' && Number.isFinite(v) && (min === undefined || v >= min) && (max === undefined || v <= max)) onChange(v)
  }
  const invalid = text.trim() === '' || !Number.isFinite(Number(text)) || (min !== undefined && Number(text) < min) || (max !== undefined && Number(text) > max)
  return (
    <input type="number" inputMode="decimal" value={text} min={min} max={max} step={step} aria-invalid={invalid}
      onChange={e => { setText(e.target.value); commit(e.target.value) }} onBlur={() => { if (invalid) setText(String(value)) }}
      className={`num ${inputCls} ${invalid ? 'border-rose-400 focus:border-rose-500 focus:ring-rose-100' : ''}`} />
  )
}

export function Select({ value, onChange, options }: { value: string; onChange: (v: string) => void; options: { value: string; label: string }[] }) {
  return (
    <select value={value} onChange={e => onChange(e.target.value)} className={inputCls}>
      {options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  )
}

export function Button({ children, onClick, disabled, tone = 'primary', type = 'button', small }: {
  children: ReactNode; onClick?: () => void; disabled?: boolean; tone?: 'primary' | 'secondary' | 'good' | 'danger'; type?: 'button' | 'submit'; small?: boolean
}) {
  const map = {
    primary: 'bg-brand-600 text-white hover:bg-brand-700', secondary: 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50',
    good: 'bg-emerald-600 text-white hover:bg-emerald-700', danger: 'border border-rose-200 bg-white text-rose-700 hover:bg-rose-50',
  }
  return (
    <button type={type} onClick={onClick} disabled={disabled}
      className={`inline-flex items-center justify-center gap-2 rounded-lg font-semibold shadow-sm disabled:cursor-not-allowed disabled:opacity-50 ${small ? 'h-8 px-3 text-xs' : 'h-10 px-4 text-sm'} ${map[tone]}`}>
      {children}
    </button>
  )
}

export function Drawer({ title, onClose, children }: { title: ReactNode; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-slate-900/30" onClick={onClose}>
      <div role="dialog" aria-modal="true" onClick={e => e.stopPropagation()} className="h-full w-full max-w-md overflow-y-auto bg-white p-6 shadow-xl">
        <div className="flex items-center justify-between gap-3">
          <h3 className="text-sm font-semibold">{title}</h3>
          <button onClick={onClose} aria-label="Close" className="rounded p-1 hover:bg-slate-100"><X className="h-4 w-4" /></button>
        </div>
        {children}
      </div>
    </div>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-lg border border-dashed border-slate-300 p-6 text-center text-sm text-slate-500">{children}</div>
}
