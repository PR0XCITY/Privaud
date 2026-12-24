import { useState } from 'react'

import {
  type ExplainerValues,
  buildFamilyValues,
  buildSummaryValues,
  formatPercent,
  formatProbability,
} from '../lib/explain'
import {
  FAMILIES,
  OUTPUTS,
  type DemoData,
  type DemoRecord,
  type Family,
  type OutputMode,
} from '../lib/schema'
import { ExplainPanel } from './ExplainPanel'
import { FAMILY_LABELS, OUTPUT_LABELS } from './labels'
import { Term } from './Term'
import { Toggle } from './Toggle'

export function SwitchSection({ data, record }: { data: DemoData; record: DemoRecord }) {
  const [f, setF] = useState<Family>('mlp_plain')
  const [o, setO] = useState<OutputMode>('full')
  const v: ExplainerValues = {
    ...buildSummaryValues(data, 'inf'),
    recordId: String(record.id),
    ...buildFamilyValues(data, record, f, o),
  }
  const q = record.families[f]
  const s = q[o]
  return (
    <section id="switches" aria-labelledby="switches-title" className="section">
      <header className="mb-7 max-w-3xl">
        <h2 id="switches-title" className="headline">
          Change what the bank runs, and what it says
        </h2>
        <p className="lede">
          Same record, trained without privacy. These results were computed in advance.
        </p>
      </header>
      <div className="grid gap-8 lg:grid-cols-2 lg:gap-14">
        <div>
          <p className="mb-2 text-sm text-mute">Model family</p>
          <Toggle
            label="Model family"
            options={FAMILIES}
            names={FAMILY_LABELS}
            value={f}
            onChange={setF}
          />
          <p className="mt-5 text-sm text-mute">Fraud score of record {record.id}</p>
          <p className="font-mono text-3xl" data-testid="family-score">
            {formatProbability(q.score)}
          </p>
          <p className="note mt-1">Precomputed. The XGBoost models do not run in your browser.</p>
          <ExplainPanel id="family" values={v} />
        </div>
        <div>
          <p className="mb-2 text-sm text-mute">What the bank’s API returns</p>
          <Toggle
            label="API output"
            options={OUTPUTS}
            names={OUTPUT_LABELS}
            value={o}
            onChange={setO}
          />
          <div className="mt-5 grid grid-cols-2 gap-4">
            <div>
              <p className="text-sm text-mute">
                {o === 'label_only' ? 'Copies that kept the label' : 'Attack score, this record'}
              </p>
              <p className="font-mono text-3xl text-signal" data-testid="output-score">
                {formatPercent(s)}
              </p>
              <svg
                viewBox="0 0 100 6"
                preserveAspectRatio="none"
                className="mt-2 h-2.5 w-full"
                role="meter"
                aria-label="Score for this record"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(100 * s)}
              >
                <rect width="100" height="6" className="fill-line" />
                <rect width={100 * s} height="6" className="fill-signal" />
              </svg>
            </div>
            <div>
              <p className="text-sm text-mute">
                Attack <Term name="AUC" />, all fraud
              </p>
              <p className="font-mono text-3xl" data-testid="output-auc">
                {v.outputAuc}
              </p>
              <p className="note">Guessing is 0.50</p>
            </div>
          </div>
          <ExplainPanel id={o === 'label_only' ? 'outputLabel' : 'outputProbability'} values={v} />
        </div>
      </div>
    </section>
  )
}
