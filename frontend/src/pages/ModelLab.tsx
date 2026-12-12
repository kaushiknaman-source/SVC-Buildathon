import { useMemo, useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { api, fmt, pts, STRATEGY_LABEL, type Evaluation } from '../api'
import { Badge, Card, ErrorBox, IntervalBar, Loading, Note } from '../ui'
import { useAsync } from '../useAsync'

const COLORS: Record<string, string> = {
  random: '#94a3b8', blanket: '#64748b', propensity: '#f59e0b', s_learner: '#a78bfa', t_learner: '#06b6d4',
  transformed_outcome: '#2563eb', x_learner: '#10b981', dr_learner: '#ec4899',
}

export default function ModelLab() {
  const ds = useAsync(() => api.datasets(), [])
  const [dataset, setDataset] = useState('hillstrom')
  const ev = useAsync(() => api.evaluation(dataset), [dataset])
  const available = ds.data?.filter(d => d.trained_outcomes.length) ?? []
  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Model lab</h1>
          <p className="mt-1 text-sm text-slate-500">Baselines vs uplift learners. Chosen by cross-validation, judged once on a locked test set.</p>
        </div>
        <div className="flex gap-1 rounded-lg bg-slate-100 p-1 text-sm">
          {available.map(d => (
            <button key={d.name} onClick={() => setDataset(d.name)}
              className={`rounded-md px-3 py-1 capitalize ${dataset === d.name ? 'bg-white font-medium shadow-sm' : 'text-slate-600'}`}>{d.name}</button>
          ))}
        </div>
      </header>
      {ev.loading ? <Loading /> : ev.error ? <ErrorBox error={ev.error} /> : <LabView ev={ev.data!} dataset={dataset} />}
    </div>
  )
}

function LabView({ ev, dataset }: { ev: Evaluation; dataset: string }) {
  const t = ev.test
  const armNames = t.arm_names.slice(1)
  const [arm, setArm] = useState(armNames[armNames.length - 1])
  const learners = Object.keys(t.learners)
  return (
    <>
      <div className="flex flex-wrap items-center gap-2 text-sm text-slate-600">
        <Badge tone="blue">Champion: {STRATEGY_LABEL[ev.champion]}</Badge>
        <Badge>{fmt(t.n_test)} test customers</Badge>
        <Badge>{ev.n_configs_tried} configurations tried</Badge>
        <Badge tone={t.n_test_evaluations === 1 ? 'green' : 'amber'}>Test set used {t.n_test_evaluations}×</Badge>
      </div>

      <Card title="Ranking quality on the locked test set" subtitle="Qini: extra responses per 1,000 customers gained by targeting in the model's order instead of at random (95% CI). 0 = no better than random."
        action={armNames.length > 1 && (
          <div className="flex gap-1 rounded-lg bg-slate-100 p-1 text-xs">{armNames.map(a => (
            <button key={a} onClick={() => setArm(a)} className={`rounded-md px-2.5 py-1 ${arm === a ? 'bg-white font-medium shadow-sm' : 'text-slate-600'}`}>{a}</button>))}
          </div>)}>
        <QiniTable ev={ev} arm={arm} learners={learners} />
        <div className="mt-6 h-72"><QiniChart ev={ev} arm={arm} learners={learners} /></div>
      </Card>

      <PolicyCard ev={ev} />
      <CalibrationCard ev={ev} arm={arm} />
      {dataset === 'hillstrom' && <SegmentsCard arm={armNames.indexOf(arm) + 1} />}

      <Card title="Cross-validation leaderboard" subtitle={ev.cv_objective}>
        <table className="w-full text-sm">
          <thead><tr className="border-b border-slate-200 text-left text-xs uppercase text-slate-500"><th className="py-2">Learner</th><th>Type</th><th>Selected settings</th><th className="text-right">CV Qini ×1000</th></tr></thead>
          <tbody>{ev.cv_leaderboard.map(r => (
            <tr key={r.learner} className="border-b border-slate-100 last:border-0">
              <td className="py-2 font-medium">{STRATEGY_LABEL[r.learner]}</td>
              <td><Badge tone={r.kind === 'uplift' ? 'blue' : 'slate'}>{r.kind}</Badge></td>
              <td className="font-mono text-xs text-slate-500">{String(r.config.base)} {JSON.stringify(r.config.params)}</td>
              <td className="num text-right">{r.cv_qini_x1000.toFixed(2)}</td>
            </tr>))}
          </tbody>
        </table>
      </Card>
    </>
  )
}

function QiniTable({ ev, arm, learners }: { ev: Evaluation; arm: string; learners: string[] }) {
  const rows = learners.map(l => ({ l, q: ev.test.learners[l].arms[arm].qini_x1000 })).sort((a, b) => b.q.value - a.q.value)
  const lo = Math.min(...rows.map(r => r.q.ci[0])), hi = Math.max(...rows.map(r => r.q.ci[1]))
  return (
    <div className="space-y-2">{rows.map(({ l, q }) => (
      <div key={l} className="grid grid-cols-[minmax(8rem,14rem)_1fr_8rem] items-center gap-4 text-sm">
        <div className={l === ev.champion ? 'font-semibold text-brand-700' : ''}>{STRATEGY_LABEL[l]}</div>
        <IntervalBar value={q.value} ci={q.ci} min={lo} max={hi} highlight={l === ev.champion} />
        <div className="num text-right"><span className="font-semibold">{q.value.toFixed(2)}</span><span className="ml-1 text-xs text-slate-500">[{q.ci[0].toFixed(1)}, {q.ci[1].toFixed(1)}]</span></div>
      </div>))}
    </div>
  )
}

function QiniChart({ ev, arm, learners }: { ev: Evaluation; arm: string; learners: string[] }) {
  const show = learners.filter(l => ['random', 'propensity', ev.champion, 't_learner', 'dr_learner'].includes(l))
  const data = useMemo(() => {
    const base = ev.test.learners[show[0]].arms[arm].qini_curve
    return base.frac.map((f, i) => {
      const row: Record<string, number> = { frac: Math.round(f * 100) }
      for (const l of show) row[l] = ev.test.learners[l].arms[arm].qini_curve.incremental[i]
      return row
    })
  }, [ev, arm, show])
  return (
    <ResponsiveContainer>
      <LineChart data={data} margin={{ left: 8, right: 16, top: 8, bottom: 8 }}>
        <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
        <XAxis dataKey="frac" unit="%" tick={{ fontSize: 12 }} label={{ value: 'customers targeted', position: 'insideBottom', offset: -4, fontSize: 12 }} />
        <YAxis tick={{ fontSize: 12 }} label={{ value: 'extra responses', angle: -90, position: 'insideLeft', fontSize: 12 }} />
        <Tooltip formatter={(v) => fmt(Number(v), 1)} labelFormatter={l => `${l}% targeted`} />
        <Legend formatter={(v) => STRATEGY_LABEL[String(v)]} wrapperStyle={{ fontSize: 12 }} />
        {show.map(l => <Line key={l} dataKey={l} dot={false} stroke={COLORS[l]} strokeWidth={l === ev.champion ? 2.5 : 1.5} isAnimationActive={false} />)}
      </LineChart>
    </ResponsiveContainer>
  )
}

function PolicyCard({ ev }: { ev: Evaluation }) {
  const budgets = ['0.2', '0.3', '0.5']
  const show = ['random', 'blanket', 'propensity', ev.champion]
  return (
    <Card title="Campaign value at a budget" subtitle="Extra responses per 1,000 customers if you contact the given share using each strategy (95% CI).">
      <div className="grid gap-6 md:grid-cols-2">
        <div>
          <div className="mb-2 text-xs font-semibold uppercase text-slate-500">Locked test set ({fmt(ev.test.n_test)} customers): primary result</div>
          <PolicyTable rows={show.map(l => ({ l, v: budgets.map(b => ev.test.learners[l].policy[b].incremental_per_1000) }))} budgets={budgets} champion={ev.champion} />
        </div>
        {ev.cv_policy && (
          <div>
            <div className="mb-2 text-xs font-semibold uppercase text-slate-500">Out-of-fold on {fmt(ev.cv_policy.n_dev)} training customers: secondary</div>
            <PolicyTable rows={show.map(l => ({ l, v: budgets.map(b => ev.cv_policy!.policy[l][b]) }))} budgets={budgets} champion={ev.champion} />
          </div>
        )}
      </div>
      <div className="mt-4"><Note>
        Both columns are shown on purpose. The test set is the pre-registered result; it is small, so its intervals are wide.
        The out-of-fold estimate uses 4× more customers but is slightly optimistic, because settings were chosen on those folds. {ev.cv_policy?.caveat}
      </Note></div>
    </Card>
  )
}

function PolicyTable({ rows, budgets, champion }: { rows: { l: string; v: { value: number; ci: [number, number] }[] }[]; budgets: string[]; champion: string }) {
  return (
    <table className="w-full text-sm">
      <thead><tr className="border-b border-slate-200 text-left text-xs uppercase text-slate-500"><th className="py-2">Strategy</th>
        {budgets.map(b => <th key={b} className="text-right">{Math.round(+b * 100)}% budget</th>)}</tr></thead>
      <tbody>{rows.map(r => (
        <tr key={r.l} className={`border-b border-slate-100 last:border-0 ${r.l === champion ? 'font-semibold text-brand-700' : ''}`}>
          <td className="py-2">{STRATEGY_LABEL[r.l]}</td>
          {r.v.map((x, i) => <td key={i} className="num text-right">{x.value.toFixed(1)}<div className="text-xs font-normal text-slate-400">[{x.ci[0].toFixed(0)}, {x.ci[1].toFixed(0)}]</div></td>)}
        </tr>))}
      </tbody>
    </table>
  )
}

function CalibrationCard({ ev, arm }: { ev: Evaluation; arm: string }) {
  const cal = ev.test.learners[ev.champion].arms[arm].calibration ?? []
  const data = cal.map(c => ({ predicted: c.predicted * 100, observed: c.observed * 100, n: c.n }))
  const lim = Math.ceil(Math.max(...data.flatMap(d => [Math.abs(d.predicted), Math.abs(d.observed)]), 1))
  return (
    <Card title="Are the predicted effect sizes trustworthy?" subtitle={`Champion, ${arm}: predicted vs observed uplift in 10 groups of test customers (points on the diagonal = well calibrated)`}>
      <div className="h-72">
        <ResponsiveContainer>
          <ScatterChart margin={{ left: 8, right: 16, top: 8, bottom: 8 }}>
            <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
            <XAxis type="number" dataKey="predicted" domain={[-lim, lim]} unit=" pts" tick={{ fontSize: 12 }} name="Predicted" />
            <YAxis type="number" dataKey="observed" domain={[-lim, lim]} unit=" pts" tick={{ fontSize: 12 }} name="Observed" />
            <ZAxis dataKey="n" range={[60, 60]} />
            <ReferenceLine segment={[{ x: -lim, y: -lim }, { x: lim, y: lim }]} stroke="#94a3b8" strokeDasharray="4 4" />
            <Tooltip formatter={(v) => `${Number(v).toFixed(2)}`} />
            <Scatter data={data} fill="#2563eb" />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <Note>Each group has ~{data[0]?.n ?? 0} test customers. Observed uplift per group is noisy, so expect scatter around the diagonal.</Note>
    </Card>
  )
}

function SegmentsCard({ arm }: { arm: number }) {
  const s = useAsync(() => api.segments('hillstrom', arm), [arm])
  return (
    <Card title="Who responds to this e-mail?" subtitle="Readable segments from a depth-3 tree fitted to the model's predictions, each checked against real held-out outcomes">
      {s.loading ? <Loading /> : s.error ? <ErrorBox error={s.error} /> : (
        <>
          <table className="w-full text-sm">
            <thead><tr className="border-b border-slate-200 text-left text-xs uppercase text-slate-500"><th className="py-2">Segment</th>
              <th className="text-right">Predicted</th><th className="text-right">Observed (test)</th><th className="text-right">Test customers</th></tr></thead>
            <tbody>{s.data!.rules.map(r => (
              <tr key={r.rule} className="border-b border-slate-100 last:border-0">
                <td className="py-2 pr-4">{r.rule}</td>
                <td className="num text-right">{pts(r.predicted_uplift)}</td>
                <td className="num text-right">{Number.isFinite(r.observed_uplift_holdout) ? pts(r.observed_uplift_holdout) : '—'}</td>
                <td className="num text-right text-slate-500">{fmt(r.n_holdout)}</td>
              </tr>))}
            </tbody>
          </table>
          <div className="mt-3"><Note>Segment rules summarise the model (tree fidelity to the model is not perfect). Observed values on small segments are noisy.</Note></div>
        </>
      )}
    </Card>
  )
}
