import type { LiveAttack } from '../lib/useLiveAttack'

const RADIUS = 84
const CENTER = 110
const ARC = `M ${CENTER - RADIUS} ${CENTER} A ${RADIUS} ${RADIUS} 0 0 1 ${CENTER + RADIUS} ${CENTER}`
const TICKS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]

function renderGaugeTick(t: number) {
  const a = Math.PI * (1 - t)
  const h = t === 0.5 ? 14 : 6
  const c = Math.cos(a)
  const s = Math.sin(a)
  return (
    <line
      key={t}
      x1={CENTER + 98 * c}
      y1={CENTER - 98 * s}
      x2={CENTER + (98 + h) * c}
      y2={CENTER - (98 + h) * s}
      className={t === 0.5 ? 'stroke-ink' : 'stroke-line'}
      strokeWidth={1.5}
    />
  )
}

export function LiveGauge({ state, label }: { state: LiveAttack; label: string }) {
  if (state.status === 'error')
    return (
      <p className="min-h-40 text-lg" role="alert">
        The attack could not run. Reload the page to try again.
      </p>
    )
  return (
    <div aria-busy={state.status === 'loading'}>
      <Gauge value={state.value?.score ?? 0} label={label} pending={!state.value} />
      <p className="text-center font-mono text-xs text-mute" data-testid="attack-time">
        {state.value
          ? `attack computed in ${state.value.milliseconds.toFixed(1)} ms on your device`
          : 'running the attack'}
      </p>
    </div>
  )
}

type GaugeProps = { value: number; label: string; pending?: boolean }

export function Gauge({ value, label, pending = false }: GaugeProps) {
  const p = Math.round(value * 100)
  return (
    <figure className="m-0">
      <figcaption className="text-sm text-mute">{label}</figcaption>
      <svg
        viewBox="0 -12 220 132"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={p}
        className="mx-auto block w-full max-w-80"
      >
        <path d={ARC} fill="none" className="stroke-line" strokeWidth={14} pathLength={100} />
        <path
          d={ARC}
          fill="none"
          className="gauge-arc stroke-signal"
          strokeWidth={14}
          pathLength={100}
          strokeDasharray={`${value * 100} 200`}
        />
        {TICKS.map(renderGaugeTick)}
        <g className="gauge-needle" transform={`rotate(${180 * value - 90} ${CENTER} ${CENTER})`}>
          <line
            x1={CENTER}
            y1={CENTER - 60}
            x2={CENTER}
            y2={CENTER - 74}
            className="stroke-ink"
            strokeWidth={3}
            strokeLinecap="round"
          />
        </g>
        <text x={CENTER} y={102} textAnchor="middle" className="fill-ink font-mono text-[40px]">
          {pending ? '…' : `${p}%`}
        </text>
      </svg>
    </figure>
  )
}
