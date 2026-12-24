import { lazy, type ChangeEvent } from 'react'

import { buildRecordValues, buildSummaryValues, pickDialExplainer } from '../lib/explain'
import {
  EPSILONS,
  findPrivacyLevel,
  formatEpsilonLabel,
  parseSliderPosition,
  type DemoData,
  type DemoRecord,
  type Epsilon,
} from '../lib/schema'
import { useFraudScore } from '../lib/useFraudScore'
import type { LiveAttack } from '../lib/useLiveAttack'
import { ExplainPanel } from './ExplainPanel'
import { FraudReadout } from './FraudReadout'
import { LiveGauge } from './Gauge'
import { Term } from './Term'
import { WhenVisible } from './WhenVisible'

const TradeoffChart = lazy(function loadTradeoffChart() {
  return import('./TradeoffChart')
})

const LEAK_SCALE = 0.002

type Props = {
  record: DemoRecord
  data: DemoData
  attack: LiveAttack
  attackInf: LiveAttack
  epsilon: Epsilon
  onEpsilon: (e: Epsilon) => void
}

function renderStop(e: Epsilon) {
  return <span key={e}>{formatEpsilonLabel(e)}</span>
}

export function DialSection({ record, data, attack, attackInf, epsilon, onEpsilon }: Props) {
  const summary = data.summary
  const f = useFraudScore(epsilon, record)
  const l = findPrivacyLevel(summary, epsilon)
  const t = l['tpr_at_0.1pct_fpr']
  const x = {
    ...buildSummaryValues(data, epsilon),
    ...buildRecordValues(record, {
      attack: attack.value,
      attackInf: attackInf.value,
      score: f.value,
    }),
  }
  function handleSliderChange(v: ChangeEvent<HTMLInputElement>) {
    const e = parseSliderPosition(v.target.value)
    if (e !== null) onEpsilon(e)
  }
  return (
    <section id="dial" aria-labelledby="dial-title" className="section">
      <header className="mb-7 max-w-3xl">
        <h2 id="dial-title" className="headline">
          Turn up the privacy
        </h2>
        <p className="lede">
          Differential privacy (<Term name="DP-SGD" />) adds noise during training. A smaller{' '}
          <Term name="epsilon">ε</Term> means more noise: less to leak, and less learned about
          fraud.
        </p>
      </header>
      <div className="dial">
        <label htmlFor="epsilon" className="flex items-baseline justify-between">
          <span className="text-sm text-mute">Privacy budget ε</span>
          <output htmlFor="epsilon" className="font-mono text-2xl" data-testid="epsilon">
            ε = {formatEpsilonLabel(epsilon)}
          </output>
        </label>
        <input
          id="epsilon"
          type="range"
          min={0}
          max={EPSILONS.length - 1}
          step={1}
          value={EPSILONS.indexOf(epsilon)}
          onChange={handleSliderChange}
          aria-valuetext={epsilon === 'inf' ? 'infinity, no privacy' : epsilon}
        />
        <div className="stops" aria-hidden="true">
          {EPSILONS.map(renderStop)}
        </div>
        <ExplainPanel id={pickDialExplainer(epsilon)} values={x} />
      </div>
      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)] lg:gap-14">
        <div>
          <p className="mb-3 font-mono">Record {record.id}</p>
          <LiveGauge state={attack} label="Attacker confidence this record was in training" />
          <ExplainPanel id="gauge" values={x} />
          <div className="mt-4">
            <FraudReadout state={f} name="dial" />
            <ExplainPanel id="score" values={x} />
          </div>
        </div>
        <div>
          <div className="scales">
            <div>
              <p className="text-sm text-mute">Attack success</p>
              <p className="font-mono text-3xl text-signal" data-testid="leak">
                {x.timesBetter}×
              </p>
              <p className="text-sm">better than guessing (1.0× is guessing)</p>
              <p className="note">
                <Term name="RMIA" /> <Term name="TPR at FPR">TPR at 0.1% FPR</Term>: {x.tprPercent}{' '}
                ± {x.tprSpread}
              </p>
            </div>
            <div className="text-right">
              <p className="text-sm text-mute">Fraud detection</p>
              <p className="font-mono text-3xl" data-testid="auprc">
                {l.auprc.mean.toFixed(3)}
              </p>
              <p className="note">
                <Term name="AUPRC" />, ± {l.auprc.std.toFixed(3)}
              </p>
            </div>
          </div>
          <div className="beam" aria-hidden="true">
            <div className="beam-side justify-end">
              <div
                className="beam-fill bg-signal"
                style={{ width: `${Math.min(100, (100 * t.mean) / LEAK_SCALE)}%` }}
              />
              <i className="chance" />
            </div>
            <div className="beam-side">
              <div className="beam-fill bg-ink" style={{ width: `${100 * l.auprc.mean}%` }} />
            </div>
          </div>
          <div className="mt-2 flex justify-between font-mono text-xs text-mute" aria-hidden="true">
            <span>0.2%</span>
            <span>0</span>
            <span>1.0</span>
          </div>
          <p className="mt-4" data-testid="audit-line">
            {epsilon === 'inf'
              ? 'No ε promised, '
              : `Promised ε = ${formatEpsilonLabel(epsilon)}, `}
            measured at least <strong className="font-mono">{x.auditBoundSelected}</strong>
          </p>
          <p className="note">
            Lower bound, average over {summary.seeds} audited runs, best of {x.auditSettings} tries
            each. Corrected for those tries: {x.auditCorrectedSelected}.
          </p>
          <ExplainPanel id="bars" values={x} />
          <WhenVisible className="mt-8 min-h-130 sm:min-h-60">
            <TradeoffChart summary={summary} epsilon={epsilon} values={x} />
          </WhenVisible>
        </div>
      </div>
    </section>
  )
}
