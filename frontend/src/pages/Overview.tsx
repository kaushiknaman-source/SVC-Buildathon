import { api, fmt, pct, pts } from '../api'
import { Card, ErrorBox, IntervalBar, Loading, Note, Stat } from '../ui'
import { useAsync } from '../useAsync'

const COLUMN_LABEL: Record<string, string> = {
  recency: 'Months since purchase', history: 'Past spend ($)', mens: "Bought men's", womens: "Bought women's", newbie: 'New customer',
}
const OUTCOME_LABEL: Record<string, string> = { visit: 'Website visit', conversion: 'Purchase', spend: 'Spend ($)' }

export default function Overview() {
  const { data: p, error, loading } = useAsync(() => api.profile('hillstrom'), [])
  if (loading) return <Loading />
  if (error || !p) return <ErrorBox error={error} />
  const visit = p.effects.filter(e => e.outcome === 'visit')
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Campaign data</h1>
        <p className="mt-1 text-sm text-slate-500">A real randomised e-mail experiment: {fmt(p.n_rows)} customers of an online retailer were
          randomly split into three groups for two weeks.</p>
      </header>

      <div className="grid gap-4 sm:grid-cols-3">
        {p.arms.map(a => (
          <Stat key={a.arm} label={a.name} value={pct(a.rates.visit)} sub={`visit rate · ${fmt(a.n)} customers · ${pct(a.rates.conversion, 2)} bought`} />
        ))}
      </div>

      <Card title="Average effect of each e-mail" subtitle="Difference from the no-email group, with 95% confidence interval">
        <div className="space-y-4">
          {p.effects.filter(e => e.outcome !== 'spend').map(e => (
            <div key={e.arm + e.outcome} className="grid grid-cols-[10rem_1fr_7rem] items-center gap-4 text-sm">
              <div><div className="font-medium">{e.arm}</div><div className="text-xs text-slate-500">{OUTCOME_LABEL[e.outcome]}</div></div>
              <IntervalBar value={e.effect} ci={e.ci} min={-0.01} max={0.09} highlight={e.outcome === 'visit'} />
              <div className="num text-right"><span className="font-semibold">{pts(e.effect, 2)}</span>
                <div className="text-xs text-slate-500">[{pts(e.ci[0], 2)}, {pts(e.ci[1], 2)}]</div></div>
            </div>
          ))}
        </div>
        <div className="mt-4"><Note>Both e-mails work <em>on average</em> (men's {pts(visit[0].effect)} visits, women's {pts(visit[1].effect)}).
          The planner asks the next question: <strong>for which customers</strong>, and <strong>with which e-mail</strong>.</Note></div>
      </Card>

      <Card title="Randomisation check" subtitle="Average customer characteristics before the campaign should be the same in every group. They are, so the groups are comparable.">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead><tr className="border-b border-slate-200 text-left text-xs uppercase text-slate-500">
              <th className="py-2 pr-4">Group</th>{Object.keys(Object.values(p.balance)[0]).map(c => <th key={c} className="py-2 pr-4 text-right">{COLUMN_LABEL[c] ?? c}</th>)}</tr></thead>
            <tbody>{Object.entries(p.balance).map(([g, row]) => (
              <tr key={g} className="border-b border-slate-100 last:border-0"><td className="py-2 pr-4 font-medium">{g}</td>
                {Object.entries(row).map(([c, v]) => <td key={c} className="num py-2 pr-4 text-right">{c === 'history' ? v.toFixed(1) : c === 'recency' ? v.toFixed(2) : `${(v * 100).toFixed(1)}%`}</td>)}</tr>))}
            </tbody>
          </table>
        </div>
      </Card>
      <p className="text-xs text-slate-400">Source: {p.citation} Licence: {p.licence}</p>
    </div>
  )
}
