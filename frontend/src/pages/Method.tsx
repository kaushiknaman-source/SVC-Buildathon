import { api } from '../api'
import { Card, ErrorBox, Loading } from '../ui'
import { useAsync } from '../useAsync'

export default function Method() {
  const { data, error, loading } = useAsync(() => api.datasets(), [])
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Method & data</h1>
        <p className="mt-1 text-sm text-slate-500">How the numbers are produced, and what they do and do not show.</p>
      </header>
      <Card title="The question we model">
        <p className="text-sm leading-relaxed text-slate-600">
          A CRM score estimates <em>who will respond</em>. Incremental estimates <em>how much each e-mail changes</em> a customer's chance
          of responding: the uplift, τ(x) = P(visit | e-mail, x) − P(visit | no e-mail, x). Nobody can see both outcomes for the same person,
          so τ is learned from a <strong>randomised experiment</strong>, where comparable customers received different e-mails by chance.
        </p>
      </Card>
      <Card title="How we keep the evaluation honest">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600">
          <li>20% of customers are locked away before any modelling (hash-checked) and used for evaluation <strong>once</strong>.</li>
          <li>Models and settings are chosen by cross-validation on the other 80% only (5 folds on Hillstrom, 3 on the much larger Criteo sample).</li>
          <li>Outcome columns can never become model inputs (automated leakage tests), and a placebo test with shuffled treatment finds no signal.</li>
          <li>Every comparison is shown with a bootstrap 95% confidence interval; where intervals overlap we say the difference is not significant.</li>
          <li>Policy values use inverse-propensity weighting with the experiment's known assignment probabilities, which is unbiased in a randomised trial.</li>
        </ul>
      </Card>
      <Card title="What is machine learning, and what is assistance">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600">
          <li><strong>Validated by the experiment:</strong> who to contact and with which e-mail, lead scores and priority tiers, expected and measured extra visits, customer groups and segment rules.</li>
          <li><strong>Rules built on the model:</strong> follow-up recommendations use each e-mail's estimated effect, but the experiment tested one e-mail per customer, so follow-up effects are not validated.</li>
          <li><strong>Writing assistance:</strong> e-mail copy, ad copy, social captions and campaign names are written by a language model if one is connected (or by labelled templates). They start from the measured audience facts but are not themselves predictions; review them before use. No customer records are sent to the language model.</li>
          <li><strong>General guidelines:</strong> social posting times are common defaults, not learned from data.</li>
        </ul>
      </Card>
      <Card title="Limitations">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600">
          <li>Public experiments validate the <strong>method</strong>. Effectiveness for a specific business needs that business's own campaign with a random holdout group.</li>
          <li>Hillstrom is a 2008 US retailer with a 2-week window. Purchases (~1%) are too rare for reliable ranking, so visits are the primary outcome.</li>
          <li>Effect sizes are small (a few percentage points) and the 12,800-customer test set cannot separate strategies that differ by a few visits per thousand.</li>
          <li>Explanations come from a surrogate model; its fidelity is shown next to every explanation.</li>
        </ul>
      </Card>
      <Card title="Datasets and licences">
        {loading ? <Loading /> : error ? <ErrorBox error={error} /> : (
          <div className="space-y-4 text-sm">
            {data!.map(d => (
              <div key={d.name} className="border-b border-slate-100 pb-3 last:border-0">
                <div className="font-medium capitalize">{d.name}</div>
                <div className="text-slate-600">{d.citation}</div>
                <div className="text-xs text-slate-500">Licence: {d.licence}</div>
                <div className="text-xs text-slate-500">Trained outcomes: {d.trained_outcomes.join(', ') || 'none yet'}</div>
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  )
}
