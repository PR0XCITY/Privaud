import { useEffect, useState } from 'react'

import { ANATOMY } from '../content/explainers'

const STEP_MS = 550

function StepDrawing({ step }: { step: number }) {
  if (step === 0)
    return (
      <>
        <rect x="10" y="26" width="30" height="38" rx="3" className="fill-line" />
        <path d="M46 45 H66" className="flow" />
        {[14, 38, 62].map(function drawModel(y) {
          return <circle key={y} cx="84" cy={y + 5} r="9" className="fill-mute" />
        })}
      </>
    )
  if (step === 1)
    return (
      <>
        <rect x="8" y="34" width="26" height="22" rx="3" className="fill-mute" />
        <path d="M40 40 H70" className="flow" />
        <path d="M70 52 H40" className="flow flow-back" />
        <path d="M76 40 L93 26 L110 40 V66 H76 Z" className="fill-signal" />
      </>
    )
  if (step === 2)
    return (
      <>
        <rect x="24" y="16" width="20" height="54" className="fill-signal" />
        <rect x="76" y="42" width="20" height="28" className="fill-mute" />
        <path d="M14 71 H106" className="stroke-line" strokeWidth="2" />
      </>
    )
  return (
    <>
      <path d="M12 60 H108" className="stroke-mute" strokeWidth="3" />
      <path d="M60 48 V72" className="stroke-ink" strokeWidth="2" strokeDasharray="3 3" />
      <circle cx="92" cy="60" r="9" className="fill-signal" />
      <path d="M86 34 l5 6 l10 -13" className="stroke-ink" strokeWidth="3" fill="none" />
    </>
  )
}

export function AnatomySection({ signal }: { signal: string }) {
  const [s, setS] = useState({ signal: '', step: 0 })
  const step = s.signal === signal ? s.step : 0
  useEffect(
    function playSteps() {
      if (!signal) return
      const t = [1, 2, 3].map(function scheduleStep(n) {
        return setTimeout(function showStep() {
          setS({ signal, step: n })
        }, n * STEP_MS)
      })
      return function cancelSteps() {
        t.forEach(clearTimeout)
      }
    },
    [signal],
  )
  function renderStep(a: (typeof ANATOMY)[number], i: number) {
    return (
      <li
        key={a.title}
        className={i <= step ? 'step step-done' : 'step'}
        aria-current={i === step ? 'step' : undefined}
      >
        <svg viewBox="0 0 120 84" aria-hidden="true">
          <StepDrawing step={i} />
        </svg>
        <h3>
          <span className="font-mono text-mute">{i + 1}</span> {a.title}
        </h3>
        <p>{a.text}</p>
      </li>
    )
  }
  return (
    <section aria-labelledby="anatomy-title" className="section pt-0 lg:pt-0">
      <h2 id="anatomy-title" className="mb-4 text-xl font-semibold">
        Anatomy of the attack
      </h2>
      <ol className="steps">{ANATOMY.map(renderStep)}</ol>
      <p className="note mt-3">The steps replay each time you pick a record below.</p>
    </section>
  )
}
