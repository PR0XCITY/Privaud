import { useState } from 'react'

import { buildSummaryValues, formatProbability } from '../lib/explain'
import { countCorrect, guessesIn, pickGameRecords, ROUNDS, type Round } from '../lib/game'
import { averageOf } from '../lib/rmia'
import type { DemoData } from '../lib/schema'
import { useLiveAttack } from '../lib/useLiveAttack'
import { ExplainPanel } from './ExplainPanel'

type Props = { data: DemoData; random?: () => number }

function describeSide(m: boolean): string {
  return m ? 'in' : 'out'
}

export function GameSection({ data, random = Math.random }: Props) {
  const [d, setD] = useState(function drawFirstGame() {
    return pickGameRecords(data.records, random)
  })
  const [n, setN] = useState(0)
  const [v, setV] = useState<Round[]>([])
  const r = d[Math.min(n, ROUNDS - 1)]
  const a = useLiveAttack('inf', r, data)
  const k = v[n]
  const over = n >= ROUNDS
  function submitGuess(g: boolean) {
    if (a.value && !k)
      setV([...v, { member: r.member, visitor: g, attacker: guessesIn(a.value.score) }])
  }
  function guessIn() {
    submitGuess(true)
  }
  function guessOut() {
    submitGuess(false)
  }
  function showNext() {
    setN(n + 1)
  }
  function resetGame() {
    setD(pickGameRecords(data.records, random))
    setN(0)
    setV([])
  }
  return (
    <section id="game" aria-labelledby="game-title" className="section">
      <header className="mb-7 max-w-3xl">
        <h2 id="game-title" className="headline">
          Beat the attacker
        </h2>
        <p className="lede">Ten records. Were they in the training data?</p>
      </header>
      <div className="grid gap-8 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)] lg:gap-14">
        <div className="card">
          {over ? (
            <p className="text-xl" data-testid="game-over">
              Finished. You got {countCorrect(v, 'visitor')} of {ROUNDS}, RMIA got{' '}
              {countCorrect(v, 'attacker')}.
            </p>
          ) : (
            <>
              <p className="text-lg">
                Round <span data-testid="round">{n + 1}</span> of {ROUNDS}
                <span className={r.fraud ? 'text-signal' : 'text-mute'}>
                  {r.fraud ? ' fraud' : ' normal'}
                </span>
              </p>
              {a.status === 'error' && (
                <p role="alert">The model could not run. Reload the page to try again.</p>
              )}
              <dl className="mt-4 grid grid-cols-2 gap-4" aria-busy={a.status === 'loading'}>
                <div>
                  <dt className="text-sm text-mute">Bank’s model, confidence in this class</dt>
                  <dd className="font-mono text-2xl">
                    {a.value ? formatProbability(a.value.target) : '…'}
                  </dd>
                </div>
                <div>
                  <dt className="text-sm text-mute">Models that never saw it, average</dt>
                  <dd className="font-mono text-2xl">
                    {a.value ? formatProbability(averageOf(a.value.references)) : '…'}
                  </dd>
                </div>
              </dl>
              {k ? (
                <div className="answer mt-5" role="status" data-testid="round-result">
                  <p className="text-lg">
                    You said {describeSide(k.visitor)}, RMIA said {describeSide(k.attacker)}. It was{' '}
                    <strong>{describeSide(k.member)}</strong>.
                  </p>
                  <button type="button" className="reveal mt-4" onClick={showNext}>
                    {n + 1 === ROUNDS ? 'See the result' : 'Next record'}
                  </button>
                </div>
              ) : (
                <div className="mt-5 grid grid-cols-2 gap-4">
                  <button type="button" className="reveal" onClick={guessIn} disabled={!a.value}>
                    In
                  </button>
                  <button type="button" className="reveal" onClick={guessOut} disabled={!a.value}>
                    Out
                  </button>
                </div>
              )}
            </>
          )}
        </div>
        <div>
          <div className="scales" data-testid="scoreboard">
            <div>
              <p className="text-sm text-mute">You</p>
              <p className="font-mono text-4xl">
                {countCorrect(v, 'visitor')}/{v.length}
              </p>
            </div>
            <div>
              <p className="text-sm text-mute">RMIA</p>
              <p className="font-mono text-4xl text-signal">
                {countCorrect(v, 'attacker')}/{v.length}
              </p>
            </div>
          </div>
          <button type="button" className="plain" onClick={resetGame}>
            Reset game
          </button>
        </div>
      </div>
      <ExplainPanel id="game" values={buildSummaryValues(data, 'inf')} />
    </section>
  )
}
