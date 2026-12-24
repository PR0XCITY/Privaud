import { lazy, type ChangeEvent } from 'react'

import {
  EPSILONS,
  findPrivacyLevel,
  formatEpsilonLabel,
  parseSliderPosition,
  type DemoRecord,
  type Epsilon,
  type Summary,
} from '../lib/schema'
import { useFraudScore } from '../lib/useFraudScore'
import { FraudReadout } from './FraudReadout'
import { Gauge } from './Gauge'
import { WhenVisible } from './WhenVisible'

const TradeoffChart = lazy(function loadTradeoffChart() {
  return import('./TradeoffChart')
})

const LEAK_SCALE = 0.002

type Props = {
  record: DemoRecord
  summary: Summary
  epsilon: Epsilon
  onEpsilon: (e: Epsilon) => void
}

function renderStop(e: Epsilon) {
  return <span key={e}>{formatEpsilonLabel(e)}</span>
}

export function DialSection({ record, summary, epsilon, onEpsilon }: Props) {
  const f = useFraudScore(epsilon, record)
  const l = findPrivacyLevel(summary, epsilon)
  const t = l['tpr_at_0.1pct_fpr']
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
          Differential privacy adds noise during training. A smaller ε means more noise: less to
          leak, and less learned about fraud.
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
          max={3}
          step={1}
          value={EPSILONS.indexOf(epsilon)}
          onChange={handleSliderChange}
          aria-valuetext={epsilon === 'inf' ? 'infinity, no privacy' : epsilon}
        />
        <div className="stops" aria-hidden="true">
          {EPSILONS.map(renderStop)}
        </div>
      </div>
      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)] lg:gap-14">
        <div>
          <p className="mb-3 font-mono">Record {record.id}</p>
          <Gauge
            value={record.attack[epsilon]}
            label="Attacker confidence this record was in training"
          />
          <div className="mt-4">
            <FraudReadout state={f} name="dial" />
          </div>
        </div>
        <div>
          <div className="scales">
            <div>
              <p className="text-sm text-mute">Attack success</p>
              <p className="font-mono text-3xl text-signal" data-testid="leak">
                {(100 * t.mean).toFixed(3)}%
              </p>
              <p className="note">RMIA TPR at 0.1% FPR, ± {(100 * t.std).toFixed(3)}</p>
            </div>
            <div className="text-right">
              <p className="text-sm text-mute">Fraud detection</p>
              <p className="font-mono text-3xl" data-testid="auprc">
                {l.auprc.mean.toFixed(3)}
              </p>
              <p className="note">AUPRC, ± {l.auprc.std.toFixed(3)}</p>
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
          <p className="note mt-3">
            The dashed mark is random guessing (0.1%). Averages over {summary.seeds} seeds and all
            records. Once any privacy is on, the attack falls to guessing and stays there. Detection
            keeps paying as ε shrinks.
          </p>
          <WhenVisible className="mt-8 min-h-130 sm:min-h-60">
            <TradeoffChart summary={summary} epsilon={epsilon} />
          </WhenVisible>
        </div>
      </div>
    </section>
  )
}
