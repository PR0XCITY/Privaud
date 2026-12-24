export type MiniBar = { label: string; value: number; spread: number; strong?: boolean }

export function MiniBars({ bars, label }: { bars: MiniBar[]; label: string }) {
  function renderBar(b: MiniBar) {
    const lo = Math.max(0, b.value - b.spread)
    const hi = Math.min(1, b.value + b.spread)
    return (
      <li key={b.label}>
        <span className="flex justify-between text-sm">
          <span>{b.label}</span>
          <span className="font-mono">{b.value.toFixed(2)}</span>
        </span>
        <svg viewBox="0 0 100 8" preserveAspectRatio="none" className="mt-1 h-4 w-full" aria-hidden>
          <rect width="100" height="8" className="fill-ground" />
          <rect
            width={100 * b.value}
            height="8"
            className={b.strong ? 'fill-signal' : 'fill-mute'}
          />
          <rect x={100 * lo} y="3.5" width={100 * (hi - lo)} height="1" className="fill-ink" />
          <line
            x1="50"
            x2="50"
            y1="0"
            y2="8"
            className="stroke-ink"
            strokeWidth="1.5"
            strokeDasharray="2 2"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      </li>
    )
  }
  return (
    <ul className="grid gap-3" aria-label={label}>
      {bars.map(renderBar)}
    </ul>
  )
}
