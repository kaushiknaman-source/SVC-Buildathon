import { BookOpen, FlaskConical, LayoutDashboard, Target } from 'lucide-react'
import { useState } from 'react'
import Method from './pages/Method'
import ModelLab from './pages/ModelLab'
import Overview from './pages/Overview'
import Planner from './pages/Planner'

const PAGES = [
  { id: 'planner', label: 'Campaign planner', icon: Target },
  { id: 'overview', label: 'Campaign data', icon: LayoutDashboard },
  { id: 'models', label: 'Model lab', icon: FlaskConical },
  { id: 'method', label: 'Method & data', icon: BookOpen },
] as const
type PageId = (typeof PAGES)[number]['id']

export default function App() {
  const [page, setPage] = useState<PageId>('planner')
  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="border-b border-slate-200 bg-white md:sticky md:top-0 md:h-screen md:w-60 md:border-b-0 md:border-r">
        <div className="flex items-center gap-2 px-5 py-5">
          <div className="grid h-8 w-8 place-items-center rounded-lg bg-brand-600 text-sm font-bold text-white">Δ</div>
          <div>
            <div className="font-semibold leading-tight text-slate-900">Incremental</div>
            <div className="text-xs text-slate-500">Market to who it moves</div>
          </div>
        </div>
        <nav className="flex gap-1 overflow-x-auto px-3 pb-3 md:flex-col md:pb-0" aria-label="Main">
          {PAGES.map(p => (
            <button key={p.id} onClick={() => setPage(p.id)} aria-current={page === p.id ? 'page' : undefined}
              className={`flex shrink-0 items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                page === p.id ? 'bg-brand-50 text-brand-700' : 'text-slate-600 hover:bg-slate-100'}`}>
              <p.icon className="h-4 w-4" />{p.label}
            </button>
          ))}
        </nav>
        <p className="hidden px-5 pt-6 text-xs leading-relaxed text-slate-400 md:block">
          Every number on screen comes from a model evaluated on real randomised-trial data it never saw.
        </p>
      </aside>
      <main className="min-w-0 flex-1 p-4 md:p-8">
        <div className="mx-auto max-w-6xl">
          {page === 'planner' && <Planner />}
          {page === 'overview' && <Overview />}
          {page === 'models' && <ModelLab />}
          {page === 'method' && <Method />}
        </div>
      </main>
    </div>
  )
}
