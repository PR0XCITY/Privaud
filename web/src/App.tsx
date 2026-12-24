import { useEffect, useState } from 'react'

import { AttackHeader, AttackSection, isAttackerRight } from './components/AttackSection'
import { DialSection } from './components/DialSection'
import { ErrorCard } from './components/ErrorCard'
import { FindingsSection } from './components/FindingsSection'
import type { Verdicts } from './components/RecordPicker'
import { loadDemoData } from './lib/data'
import type { DemoData, Epsilon } from './lib/schema'

export function Dashboard({ data }: { data: DemoData }) {
  const [n, setN] = useState(1)
  const [e, setE] = useState<Epsilon>('inf')
  const [v, setV] = useState<Verdicts>({})
  const r = data.records[n - 1]
  function revealAnswer() {
    setV({ ...v, [r.id]: isAttackerRight(r) })
  }
  return (
    <>
      <AttackSection
        records={data.records}
        record={r}
        verdicts={v}
        onSelect={setN}
        onReveal={revealAnswer}
      />
      <DialSection record={r} summary={data.summary} epsilon={e} onEpsilon={setE} />
      <FindingsSection summary={data.summary} />
    </>
  )
}

export function App() {
  const [d, setD] = useState<DemoData | null>(null)
  const [x, setX] = useState(false)
  useEffect(function loadDataOnce() {
    loadDemoData().then(setD, function reportInvalidData(q: unknown) {
      console.error('demo data rejected', q)
      setX(true)
    })
  }, [])
  return (
    <>
      <nav className="topbar" aria-label="Sections">
        <span className="font-mono">privaud</span>
        <a href="#attack">Attack</a>
        <a href="#dial">Privacy dial</a>
        <a href="#findings">Findings</a>
      </nav>
      {x ? (
        <ErrorCard />
      ) : (
        <main>
          <AttackHeader />
          {d ? (
            <Dashboard data={d} />
          ) : (
            <p className="section loading min-h-screen text-mute lg:pt-0" role="status">
              Loading records
            </p>
          )}
        </main>
      )}
    </>
  )
}
