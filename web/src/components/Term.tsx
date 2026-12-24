import { Fragment, useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'

import { GLOSSARY, type TermKey } from '../content/glossary'

const TIP_WIDTH = 240

export function Term({ name, children }: { name: TermKey; children?: ReactNode }) {
  const i = useId()
  const [o, setO] = useState(false)
  const [r, setR] = useState(false)
  const b = useRef<HTMLButtonElement>(null)
  function show() {
    const x = b.current?.getBoundingClientRect().left ?? 0
    setR(x + TIP_WIDTH > document.documentElement.clientWidth)
    setO(true)
  }
  function hide() {
    setO(false)
  }
  function closeOnEscape(v: KeyboardEvent) {
    if (v.key === 'Escape') setO(false)
  }
  return (
    <span className="term" onMouseEnter={show} onMouseLeave={hide}>
      <button
        ref={b}
        type="button"
        aria-describedby={i}
        onFocus={show}
        onBlur={hide}
        onClick={show}
        onKeyDown={closeOnEscape}
      >
        {children ?? name}
      </button>
      <span
        id={i}
        role="tooltip"
        className={['tip', o ? 'tip-open' : '', r ? 'tip-right' : ''].join(' ')}
      >
        {GLOSSARY[name]}
      </span>
    </span>
  )
}

export function RichText({ text }: { text: string }) {
  function renderPart(p: string, i: number) {
    return i % 2 && p in GLOSSARY ? (
      <Term key={i} name={p as TermKey} />
    ) : (
      <Fragment key={i}>{p}</Fragment>
    )
  }
  return <>{text.split(/\[\[(.+?)\]\]/).map(renderPart)}</>
}
