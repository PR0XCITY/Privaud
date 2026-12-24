import type { ReactNode } from 'react'

import type { ExplainerId } from '../content/explainers'
import { buildSummaryValues, type ExplainerValues } from '../lib/explain'
import { formatEpsilonLabel, type DemoData } from '../lib/schema'
import { ExplainPanel } from './ExplainPanel'
import { FAMILY_LABELS, OUTPUT_LABELS } from './labels'
import { MiniBars, type MiniBar } from './MiniBars'

type CardProps = {
  title: string
  line: ReactNode
  bars: MiniBar[]
  id: ExplainerId
  values: ExplainerValues
}

function Card({ title, line, bars, id, values }: CardProps) {
  return (
    <article className="card" data-testid={`card-${id}`}>
      <h3 className="text-xl font-semibold">{title}</h3>
      <p className="mt-1 mb-4 text-mute">{line}</p>
      <MiniBars bars={bars} label={`Attack AUC on fraud records: ${title}`} />
      <p className="note mt-2">Attack AUC on fraud. Dashed: guessing.</p>
      <ExplainPanel id={id} values={values} />
    </article>
  )
}

export function FindingsCards({ data }: { data: DemoData }) {
  const s = data.summary
  const v = buildSummaryValues(data, 'inf')
  const w = s.worst.map(function toWorstBar(q) {
    return {
      label: `ε = ${formatEpsilonLabel(q.epsilon)}`,
      value: q.auc.mean,
      spread: q.auc.std,
      strong: q.epsilon === 'inf',
    }
  })
  const f = s.families.map(function toFamilyBar(q) {
    return {
      label: FAMILY_LABELS[q.family],
      value: q.fraud_auc.mean,
      spread: q.fraud_auc.std,
      strong: q.family !== 'mlp_plain',
    }
  })
  const o = s.outputs
    .filter(function isNeuralNetwork(q) {
      return q.family === 'mlp_plain'
    })
    .map(function toOutputBar(q) {
      return {
        label: OUTPUT_LABELS[q.output],
        value: q.auc.mean,
        spread: q.auc.std,
        strong: q.output === 'full',
      }
    })
  return (
    <div className="mt-10 grid items-start gap-6 lg:grid-cols-3">
      <Card
        id="worst"
        values={v}
        title="The worst-off records"
        line={`The most exposed fraud records score ${v.worstAucInf} without privacy and ${v.worstAucTen} at ε = 10.`}
        bars={w}
      />
      <Card
        id="families"
        values={v}
        title="Banks’ models"
        line={`Tuned XGBoost leaks ${v.familyAucTuned} on fraud, against ${v.familyAucMlp} for the neural network.`}
        bars={f}
      />
      <Card
        id="defences"
        values={v}
        title="Free defences"
        line={`Returning less detail moves the attack from ${v.defenceFull} to ${v.defenceRounded} (rounded) and ${v.defenceLabel} (label only).`}
        bars={o}
      />
    </div>
  )
}
