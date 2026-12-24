import { lazy, useState } from 'react'

import { buildSummaryValues } from '../lib/explain'
import { findPrivacyLevel, type DemoData, type PrivacyLevel, type Summary } from '../lib/schema'
import { ExplainPanel } from './ExplainPanel'
import { FindingsCards } from './FindingsCards'
import type { LeakageMetric } from './LeakageChart'
import { WhenVisible } from './WhenVisible'

const LeakageChart = lazy(function loadLeakageChart() {
  return import('./LeakageChart')
})

type Fact = { value: string; line: string; strong: boolean }

function buildHeadlineFacts(s: Summary): Fact[] {
  const n = findPrivacyLevel(s, 'inf')
  const d = findPrivacyLevel(s, '10')
  const h = findPrivacyLevel(s, '0.5')
  return [
    {
      value: n.fraud_auc.mean.toFixed(2),
      line: 'Attack AUC on fraud records without privacy. Guessing scores 0.50.',
      strong: true,
    },
    {
      value: n.normal_auc.mean.toFixed(2),
      line: 'The same attack on normal records. No better than guessing.',
      strong: false,
    },
    {
      value: d.fraud_auc.mean.toFixed(2),
      line: 'Attack AUC on fraud at ε = 10, the lightest privacy tested.',
      strong: false,
    },
    {
      value: `${n.auprc.mean.toFixed(2)} → ${h.auprc.mean.toFixed(2)}`,
      line: `Fraud detection (AUPRC) from no privacy to ε = 0.5. At ε = 10 it is ${d.auprc.mean.toFixed(2)}.`,
      strong: false,
    },
  ]
}

function renderFact(f: Fact) {
  return (
    <li key={f.line} className="fact">
      <p className={`font-mono text-3xl whitespace-nowrap ${f.strong ? 'text-signal' : ''}`}>
        {f.value}
      </p>
      <p className="mt-1 text-sm text-mute">{f.line}</p>
    </li>
  )
}

export function FindingsSection({ data }: { data: DemoData }) {
  const summary = data.summary
  const [m, setM] = useState<LeakageMetric>('auc')
  const k = summary.epsilons.filter(function hasSignificantGap(l: PrivacyLevel) {
    return (m === 'auc' ? l.class_auc_p : l.class_tpr_p) < 0.05
  }).length
  function showAuc() {
    setM('auc')
  }
  function showTpr() {
    setM('tpr')
  }
  return (
    <section id="findings" aria-labelledby="findings-title" className="section">
      <header className="mb-7 max-w-3xl">
        <h2 id="findings-title" className="headline">
          Fraud leaks. Normal transactions do not.
        </h2>
        <p className="lede">
          Averaged over every record the leak is invisible, because fraud is so rare. Split by
          class, it shows.
        </p>
      </header>
      <div className="grid gap-10 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)] lg:gap-14">
        <div>
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <p className="flex gap-5 text-sm text-mute">
              <span>
                <i className="key bg-signal" /> fraud
              </span>
              <span>
                <i className="key bg-mute" /> normal
              </span>
              <span>dashed: guessing</span>
            </p>
            <div className="toggle" role="group" aria-label="Leakage measure">
              <button type="button" aria-pressed={m === 'auc'} onClick={showAuc}>
                Attack AUC
              </button>
              <button type="button" aria-pressed={m === 'tpr'} onClick={showTpr}>
                TPR at 1% FPR
              </button>
            </div>
          </div>
          <WhenVisible className="min-h-75">
            <LeakageChart summary={summary} metric={m} />
          </WhenVisible>
          <p className="note mt-3">
            Per-class leakage by ε, RMIA, mean ± std over {summary.seeds} seeds. The gap between
            fraud and normal is statistically significant at {k} of {summary.epsilons.length} levels
            (paired t-test, Holm-adjusted).
          </p>
          <ExplainPanel id="leakage" values={buildSummaryValues(data, 'inf')} />
        </div>
        <ul className="grid content-start gap-6 sm:grid-cols-2 lg:grid-cols-1">
          {buildHeadlineFacts(summary).map(renderFact)}
        </ul>
      </div>
      <FindingsCards data={data} />
      <p className="note mt-8 max-w-3xl">
        No detected leak does not mean none exists: a stronger attack might still find one.
      </p>
    </section>
  )
}
