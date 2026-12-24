import { useState, type SyntheticEvent } from 'react'

import { EXPLAINERS, type ExplainerId } from '../content/explainers'
import { fillTemplate, listPlaceholders, type ExplainerValues } from '../lib/explain'
import { RichText } from './Term'

function isWideScreen(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(min-width: 1024px)').matches
}

export function ExplainPanel({ id, values }: { id: ExplainerId; values: ExplainerValues }) {
  const [o, setO] = useState(isWideScreen)
  const x = EXPLAINERS[id]
  const w = listPlaceholders(id).every(function hasValue(k) {
    return k in values
  })
  function trackOpen(v: SyntheticEvent<HTMLDetailsElement>) {
    setO(v.currentTarget.open)
  }
  return (
    <details className="explain" open={o} onToggle={trackOpen} data-testid={`explain-${id}`}>
      <summary>
        How this works<span className="sr-only">: {x.title}</span>
      </summary>
      {w ? (
        <div className="explain-body">
          <h3>What you are seeing</h3>
          <p>
            <RichText text={fillTemplate(x.see, values)} />
          </p>
          <h3>How it is computed</h3>
          <p>
            <RichText text={fillTemplate(x.how, values)} />
          </p>
          <h3>Why it matters</h3>
          <p>
            <RichText text={fillTemplate(x.why, values)} />
          </p>
        </div>
      ) : (
        <p className="explain-body">Waiting for the numbers for this record.</p>
      )}
    </details>
  )
}
