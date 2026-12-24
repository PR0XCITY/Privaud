import { useEffect, useState } from 'react'

import { predictFraudScore, type Prediction } from './predictor'
import type { DemoRecord, Epsilon } from './schema'

type Result = { epsilon: Epsilon; id: number; value: Prediction | null }

export type FraudScore = { status: 'loading' | 'ready' | 'error'; value: Prediction | null }

export function useFraudScore(e: Epsilon, d: DemoRecord): FraudScore {
  const [r, setR] = useState<Result | null>(null)
  useEffect(
    function recomputeFraudScore() {
      let on = true
      predictFraudScore(e, d.features).then(
        function storeScore(v) {
          if (on) setR({ epsilon: e, id: d.id, value: v })
        },
        function storeFailure(x: unknown) {
          console.error('fraud score failed', x)
          if (on) setR({ epsilon: e, id: d.id, value: null })
        },
      )
      return function ignoreStaleResult() {
        on = false
      }
    },
    [e, d],
  )
  if (!r || r.epsilon !== e || (r.id !== d.id && !r.value))
    return { status: 'loading', value: null }
  return { status: r.value ? 'ready' : 'error', value: r.value }
}
