import type { FraudScore } from '../lib/useFraudScore'

function formatFraudScore(v: number): string {
  if (v > 0 && v < 0.0001) return '<0.01%'
  if (v < 1 && v > 0.9999) return '>99.99%'
  return `${(100 * v).toFixed(2)}%`
}

export function FraudReadout({ state, name }: { state: FraudScore; name: string }) {
  return (
    <div aria-live="polite" aria-busy={state.status === 'loading'}>
      <p className="text-sm text-mute">Fraud score, computed in this browser</p>
      {state.status === 'loading' && (
        <p className="loading mt-1 font-mono text-3xl text-mute" role="status">
          Loading model
        </p>
      )}
      {state.status === 'error' && (
        <p className="mt-1 text-lg" role="alert">
          The model could not run. Reload the page to try again.
        </p>
      )}
      {state.value && (
        <>
          <p className="mt-1 font-mono text-3xl" data-testid={`score-${name}`}>
            {formatFraudScore(state.value.score)}
          </p>
          <p className="mt-1 font-mono text-xs text-mute">
            {state.value.milliseconds.toFixed(1)} ms on your device
          </p>
        </>
      )}
    </div>
  )
}
