import { useEffect, useState } from 'react'

import { runLiveAttack } from './predictor'
import type { AttackResult } from './rmia'
import type { DemoData, DemoRecord, Epsilon } from './schema'

export type LiveAttack = { status: 'loading' | 'ready' | 'error'; value: AttackResult | null }

type Stored = { epsilon: Epsilon; id: number; value: AttackResult | null }

export function useLiveAttack(e: Epsilon, r: DemoRecord, d: DemoData): LiveAttack {
  const [s, setS] = useState<Stored | null>(null)
  const a = d.summary.settings.offline_a
  useEffect(
    function recomputeAttack() {
      let on = true
      runLiveAttack(e, r, d.population, a).then(
        function storeResult(v) {
          if (on) setS({ epsilon: e, id: r.id, value: v })
        },
        function storeFailure(x: unknown) {
          console.error('live attack failed', x)
          if (on) setS({ epsilon: e, id: r.id, value: null })
        },
      )
      return function ignoreStaleResult() {
        on = false
      }
    },
    [e, r, d.population, a],
  )
  if (!s || s.epsilon !== e || s.id !== r.id) return { status: 'loading', value: null }
  return { status: s.value ? 'ready' : 'error', value: s.value }
}
