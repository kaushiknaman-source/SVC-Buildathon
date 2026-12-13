import {
  BarChart3, BookOpen, CalendarClock, FlaskConical, LayoutDashboard, Megaphone, PenLine, Target, Users,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, type AppConfig } from './api'
import { ConfigContext, DEFAULT_CONFIG, NavContext } from './config'
import Campaigns from './pages/Campaigns'
import Dashboard from './pages/Dashboard'
import FollowUps from './pages/FollowUps'
import Leads from './pages/Leads'
import Method from './pages/Method'
import ModelLab from './pages/ModelLab'
import Overview from './pages/Overview'
import Planner from './pages/Planner'
import Studio from './pages/Studio'

const SECTIONS = [
  { title: 'Grow', pages: [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'leads', label: 'Leads', icon: Users },
    { id: 'followups', label: 'Follow-ups', icon: CalendarClock },
  ] },
  { title: 'Campaigns', pages: [
    { id: 'planner', label: 'Campaign planner', icon: Target },
    { id: 'campaigns', label: 'Campaign generator', icon: Megaphone },
    { id: 'studio', label: 'Content studio', icon: PenLine },
  ] },
  { title: 'Evidence', pages: [
    { id: 'models', label: 'Model lab', icon: FlaskConical },
    { id: 'overview', label: 'Campaign data', icon: BarChart3 },
    { id: 'method', label: 'Method & data', icon: BookOpen },
  ] },
] as const
type PageId = (typeof SECTIONS)[number]['pages'][number]['id']
const IDS = SECTIONS.flatMap(s => s.pages.map(p => p.id)) as PageId[]

const fromHash = (): PageId => {
  const h = window.location.hash.replace('#', '') as PageId
  return IDS.includes(h) ? h : 'dashboard'
}

export default function App() {
  const [page, setPage] = useState<PageId>(fromHash)
  const [config, setConfig] = useState<AppConfig>(DEFAULT_CONFIG)
  useEffect(() => { api.config().then(setConfig).catch(() => {}) }, [])
  useEffect(() => {
    const onHash = () => setPage(fromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  const go = (p: string) => {
    if (IDS.includes(p as PageId)) { window.location.hash = p; setPage(p as PageId); window.scrollTo(0, 0) }
  }
  return (
    <ConfigContext.Provider value={config}>
      <NavContext.Provider value={go}>
        <div className="flex min-h-screen flex-col md:flex-row">
          <aside className="border-b border-slate-200 bg-white md:sticky md:top-0 md:h-screen md:w-60 md:shrink-0 md:overflow-y-auto md:border-b-0 md:border-r">
            <div className="flex items-center gap-2 px-5 py-5">
              <div className="grid h-8 w-8 place-items-center rounded-lg bg-brand-600 text-sm font-bold text-white">Δ</div>
              <div>
                <div className="font-semibold leading-tight text-slate-900">Incremental</div>
                <div className="text-xs text-slate-500">Market to who it moves</div>
              </div>
            </div>
            <nav className="flex gap-1 overflow-x-auto px-3 pb-3 md:block md:space-y-4 md:pb-6" aria-label="Main">
              {SECTIONS.map(s => (
                <div key={s.title} className="contents md:block">
                  <div className="hidden px-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400 md:block">{s.title}</div>
                  {s.pages.map(p => (
                    <button key={p.id} onClick={() => go(p.id)} aria-current={page === p.id ? 'page' : undefined}
                      className={`flex w-auto shrink-0 items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors md:w-full ${
                        page === p.id ? 'bg-brand-50 text-brand-700' : 'text-slate-600 hover:bg-slate-100'}`}>
                      <p.icon className="h-4 w-4" />{p.label}
                    </button>
                  ))}
                </div>
              ))}
            </nav>
            {config.demo_mode && (
              <p className="mx-3 hidden rounded-lg bg-amber-50 p-3 text-xs leading-relaxed text-amber-800 md:block">
                Public demo: data is shared with other visitors and resets when the server restarts. Uploads are off.
              </p>
            )}
          </aside>
          <main className="min-w-0 flex-1 p-4 md:p-8">
            <div className="mx-auto max-w-6xl">
              {page === 'dashboard' && <Dashboard />}
              {page === 'leads' && <Leads />}
              {page === 'followups' && <FollowUps />}
              {page === 'planner' && <Planner />}
              {page === 'campaigns' && <Campaigns />}
              {page === 'studio' && <Studio />}
              {page === 'models' && <ModelLab />}
              {page === 'overview' && <Overview />}
              {page === 'method' && <Method />}
            </div>
          </main>
        </div>
      </NavContext.Provider>
    </ConfigContext.Provider>
  )
}
