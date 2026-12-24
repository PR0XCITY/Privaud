import { Suspense, useEffect, useRef, useState, type ReactNode } from 'react'

export function WhenVisible({ className, children }: { className: string; children: ReactNode }) {
  const [v, setV] = useState(typeof IntersectionObserver === 'undefined')
  const b = useRef<HTMLDivElement>(null)
  useEffect(
    function watchForApproach() {
      if (v || !b.current) return
      const o = new IntersectionObserver(
        function showWhenNear(k) {
          if (
            k.some(function isNear(q) {
              return q.isIntersecting
            })
          )
            setV(true)
        },
        { rootMargin: '400px' },
      )
      o.observe(b.current)
      return function stopWatching() {
        o.disconnect()
      }
    },
    [v],
  )
  const f = <p className="note">Loading chart</p>
  return (
    <div ref={b} className={className}>
      {v ? <Suspense fallback={f}>{children}</Suspense> : f}
    </div>
  )
}
