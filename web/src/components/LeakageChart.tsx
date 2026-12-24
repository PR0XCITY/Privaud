import { memo } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { formatEpsilonLabel, type PrivacyLevel, type Summary } from '../lib/schema'
import { INK, LINE, MUTE, SIGNAL, TICK, TOOLTIP } from './chart'

export type LeakageMetric = 'auc' | 'tpr'

const SETTINGS = {
  auc: { fraud: 'fraud_auc', normal: 'normal_auc', chance: 0.5, scale: 1, domain: [-0.1, 0.2] },
  tpr: {
    fraud: 'fraud_tpr_at_1pct_fpr',
    normal: 'normal_tpr_at_1pct_fpr',
    chance: 1,
    scale: 100,
    domain: [-3, 15],
  },
} as const

const TICKS = { auc: [-0.1, 0, 0.1, 0.2], tpr: [-1, 4, 9, 14] }

function LeakageChart({ summary, metric }: { summary: Summary; metric: LeakageMetric }) {
  const c = SETTINGS[metric]
  function buildGroup(l: PrivacyLevel) {
    return {
      label: formatEpsilonLabel(l.epsilon),
      fraud: c.scale * l[c.fraud].mean - c.chance,
      fraudSpread: c.scale * l[c.fraud].std,
      normal: c.scale * l[c.normal].mean - c.chance,
      normalSpread: c.scale * l[c.normal].std,
    }
  }
  function formatFromChance(v: unknown): string {
    const n = Number(v) + c.chance
    return metric === 'auc' ? n.toFixed(1) : `${n.toFixed(0)}%`
  }
  function formatValue(v: unknown, n: unknown): [string, string] {
    const k = Number(v) + c.chance
    return [
      metric === 'auc' ? k.toFixed(3) : `${k.toFixed(2)}%`,
      n === 'fraud' ? 'Fraud records' : 'Normal records',
    ]
  }
  function formatHeading(v: unknown): string {
    return `ε = ${String(v)}`
  }
  return (
    <ResponsiveContainer width="100%" height={300}>
      <BarChart
        data={summary.epsilons.map(buildGroup)}
        margin={{ top: 8, right: 8, bottom: 4, left: 0 }}
        barGap={3}
      >
        <CartesianGrid stroke={LINE} vertical={false} />
        <XAxis dataKey="label" tick={TICK} stroke={LINE} />
        <YAxis
          domain={[c.domain[0], c.domain[1]]}
          ticks={TICKS[metric]}
          tick={TICK}
          stroke={LINE}
          width={46}
          tickFormatter={formatFromChance}
          allowDataOverflow
        />
        <Tooltip
          contentStyle={TOOLTIP}
          itemStyle={{ color: INK }}
          formatter={formatValue}
          labelFormatter={formatHeading}
          cursor={{ fill: LINE, fillOpacity: 0.4 }}
        />
        <ReferenceLine y={0} stroke={INK} strokeDasharray="3 4" />
        <Bar dataKey="fraud" fill={SIGNAL} maxBarSize={34} isAnimationActive={false}>
          <ErrorBar dataKey="fraudSpread" stroke={INK} strokeWidth={1.5} width={4} />
        </Bar>
        <Bar dataKey="normal" fill={MUTE} maxBarSize={34} isAnimationActive={false}>
          <ErrorBar dataKey="normalSpread" stroke={INK} strokeWidth={1.5} width={4} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

export default memo(LeakageChart)
