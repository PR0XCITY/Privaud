import { useEffect, useState } from 'react'

import { AnatomySection } from './components/AnatomySection'
import { AttackHeader, AttackSection, isAttackerRight } from './components/AttackSection'
import { DialSection } from './components/DialSection'
import { ErrorCard } from './components/ErrorCard'
import { FindingsSection } from './components/FindingsSection'
import { GameSection } from './components/GameSection'
import type { Verdicts } from './components/RecordPicker'
import { SwitchSection } from './components/SwitchSection'
import { loadDemoData } from './lib/data'
import { findMostExposedFraudMember, type DemoData, type Epsilon } from './lib/schema'
import { useLiveAttack } from './lib/useLiveAttack'

export function Dashboard({ data }: { data: DemoData }) {
  const [n, setN] = useState(function openOnMostExposed() {
    return findMostExposedFraudMember(data.records).id
  })
  const [e, setE] = useState<Epsilon>('inf')
  const [v, setV] = useState<Verdicts>({})
  const r = data.records[n - 1]
  const a = useLiveAttack('inf', r, data)
  const b = useLiveAttack(e, r, data)
  function revealAnswer() {
    if (a.value) setV({ ...v, [r.id]: isAttackerRight(r, a.value.score) })
  }
  return (
    <>
      <AnatomySection signal={a.value ? `${r.id}` : ''} />
      <AttackSection
        data={data}
        attack={a}
        record={r}
        verdicts={v}
        onSelect={setN}
        onReveal={revealAnswer}
      />
      <DialSection record={r} data={data} attack={b} attackInf={a} epsilon={e} onEpsilon={setE} />
      <SwitchSection data={data} record={r} />
      <GameSection data={data} />
      <FindingsSection data={data} />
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
        <a href="#game">Game</a>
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
