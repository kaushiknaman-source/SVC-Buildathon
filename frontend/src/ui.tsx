import { AlertTriangle, Info, Loader2 } from 'lucide-react'
import type { ReactNode } from 'react'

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
