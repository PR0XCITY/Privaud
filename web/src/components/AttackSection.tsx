import type { DemoRecord } from '../lib/schema'
import { useFraudScore } from '../lib/useFraudScore'
import { FraudReadout } from './FraudReadout'
import { Gauge } from './Gauge'
import { RecordPicker, type Verdicts } from './RecordPicker'

export function isAttackerRight(r: DemoRecord): boolean {
  return r.attack.inf > 0.5 === r.member
}

export function AttackHeader() {
  return (
    <header id="attack" className="mx-auto max-w-7xl px-5 pt-10 pb-7 sm:px-10 lg:pt-12">
      <h1 id="attack-title" className="headline">
        Was this transaction in the training data?
      </h1>
      <p className="lede max-w-3xl">
        The attacker never sees the training set. They query a fraud model trained without privacy
        protection, compare it with models of their own, and guess.
      </p>
    </header>
  )
}

type Props = {
  records: DemoRecord[]
  record: DemoRecord
  verdicts: Verdicts
  onSelect: (n: number) => void
  onReveal: () => void
}

export function AttackSection({ records, record, verdicts, onSelect, onReveal }: Props) {
  const f = useFraudScore('inf', record)
  const k = verdicts[record.id]
  const v = Object.values(verdicts)
  const w = v.filter(Boolean).length
  return (
    <section aria-labelledby="attack-title" className="section pt-0 lg:pt-0">
      <div className="grid gap-8 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] lg:gap-14">
        <RecordPicker
          records={records}
          selected={record.id}
          verdicts={verdicts}
          onSelect={onSelect}
        />
        <div>
          <p className="mb-4 text-lg">
            <span className="font-mono">Record {record.id}</span>
            <span className={record.fraud ? 'text-signal' : 'text-mute'}>
              {record.fraud ? ' fraud' : ' normal'}
            </span>
          </p>
          <Gauge
            value={record.attack.inf}
            label="Attacker confidence this record was in training"
          />
          <div className="mt-5 grid gap-6 sm:grid-cols-2">
            <FraudReadout state={f} name="attack" />
            <div className="min-h-24">
              {k === undefined ? (
                <button type="button" className="reveal" onClick={onReveal}>
                  Reveal
                </button>
              ) : (
                <div role="status" className="answer" data-testid="answer">
                  <p className="text-lg">
                    {record.member ? 'It was in training.' : 'It was not in training.'}
                  </p>
                  <p className="mt-1 text-sm text-mute">
                    The attacker was <strong className="text-ink">{k ? 'right' : 'wrong'}</strong>.
                  </p>
                </div>
              )}
              {v.length > 0 && (
                <p className="mt-3 text-sm text-mute" data-testid="tally">
                  Right on{' '}
                  <span className="font-mono text-ink">
                    {w} of {v.length}
                  </span>{' '}
                  revealed
                </p>
              )}
            </div>
          </div>
          <p className="note mt-5">
            Confidence is an RMIA score: how this record ranks against transactions the model never
            trained on. It is not a calibrated probability. Unseen records average about 50%, and
            above 50% counts as a guess of “in training”.
          </p>
        </div>
      </div>
    </section>
  )
}
