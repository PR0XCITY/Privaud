import { memo } from 'react'
import {
  CartesianGrid,
  ErrorBar,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type { ExplainerId } from '../content/explainers'
import type { ExplainerValues } from '../lib/explain'
import { formatEpsilonLabel, type Epsilon, type PrivacyLevel, type Summary } from '../lib/schema'
import { ExplainPanel } from './ExplainPanel'
import { INK, LINE, MUTE, SIGNAL, TICK, TOOLTIP } from './chart'

type Point = { label: string; value: number; spread: number }

type PanelProps = {
  title: string
  points: Point[]
  color: string
  max: number
  digits: number
  selected: string
  chance?: number
  explainer: ExplainerId
  values: ExplainerValues
}

function Panel(q: PanelProps) {
  const { title, points, color, max, digits, selected, chance, explainer, values } = q
  function formatValue(v: unknown): [string, string] {
    return [Number(v).toFixed(digits), title]
  }
  function formatHeading(v: unknown): string {
    return `ε = ${String(v)}`
  }
  return (
    <div>
      <h3 className="mb-2 text-sm text-mute">{title}</h3>
      <ResponsiveContainer width="100%" height={210}>
        <LineChart data={points} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
          <CartesianGrid stroke={LINE} vertical={false} />
          <XAxis dataKey="label" tick={TICK} stroke={LINE} padding={{ left: 12, right: 12 }} />
          <YAxis domain={[0, max]} tick={TICK} stroke={LINE} width={46} tickCount={5} />
          <Tooltip
            contentStyle={TOOLTIP}
            itemStyle={{ color: INK }}
            formatter={formatValue}
            labelFormatter={formatHeading}
            cursor={{ stroke: MUTE }}
          />
          <ReferenceLine x={selected} stroke={MUTE} strokeWidth={22} strokeOpacity={0.2} />
          {chance !== undefined && (
            <ReferenceLine y={chance} stroke={INK} strokeDasharray="3 4" strokeOpacity={0.7} />
          )}
          <Line
            dataKey="value"
            stroke={color}
            strokeWidth={2}
            dot={{ r: 4, fill: color, strokeWidth: 0 }}
            isAnimationActive={false}
          >
            <ErrorBar dataKey="spread" stroke={color} strokeWidth={1.5} width={4} />
          </Line>
        </LineChart>
      </ResponsiveContainer>
      <ExplainPanel id={explainer} values={values} />
    </div>
  )
}

function buildUtilityPoint(l: PrivacyLevel): Point {
  return { label: formatEpsilonLabel(l.epsilon), value: l.auprc.mean, spread: l.auprc.std }
}

function buildLeakPoint(l: PrivacyLevel): Point {
  const t = l['tpr_at_0.1pct_fpr']
  return { label: formatEpsilonLabel(l.epsilon), value: 100 * t.mean, spread: 100 * t.std }
}

type Props = { summary: Summary; epsilon: Epsilon; values: ExplainerValues }

function TradeoffChart({ summary, epsilon, values }: Props) {
  const s = formatEpsilonLabel(epsilon)
  return (
    <div className="grid gap-6 sm:grid-cols-2">
      <Panel
        title="Attack success (TPR %) by ε"
        points={summary.epsilons.map(buildLeakPoint)}
        color={SIGNAL}
        max={0.2}
        digits={3}
        selected={s}
        chance={0.1}
        explainer="leakTrend"
        values={values}
      />
      <Panel
        title="Fraud detection (AUPRC) by ε"
        points={summary.epsilons.map(buildUtilityPoint)}
        color={INK}
        max={1}
        digits={3}
        selected={s}
        explainer="detectionTrend"
        values={values}
      />
    </div>
  )
}

export default memo(TradeoffChart)
