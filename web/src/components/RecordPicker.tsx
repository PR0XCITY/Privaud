import { useState, type ChangeEvent, type MouseEvent } from 'react'

import { EXPOSED_COUNT } from '../lib/explain'
import { parseRecordId, sortByVulnerability, type DemoRecord } from '../lib/schema'

export type Verdicts = Record<number, boolean>

type Props = {
  records: DemoRecord[]
  selected: number
  verdicts: Verdicts
  onSelect: (n: number) => void
}

function describeClass(r: DemoRecord): string {
  return r.fraud ? 'fraud' : 'normal'
}

export function RecordPicker({ records, selected, verdicts, onSelect }: Props) {
  const [x, setX] = useState(false)
  const s = sortByVulnerability(records)
  const t = new Set(
    s.slice(0, EXPOSED_COUNT).map(function takeId(r) {
      return r.id
    }),
  )
  const v = x ? s : records
  function toggleExposed() {
    setX(!x)
  }
  function selectValidRecord(v: unknown) {
    const n = parseRecordId(v)
    if (n !== null) onSelect(n)
  }
  function handleListChange(v: ChangeEvent<HTMLSelectElement>) {
    selectValidRecord(v.target.value)
  }
  function handleCellClick(v: MouseEvent<HTMLDivElement>) {
    const c = (v.target as HTMLElement).closest('[data-id]')
    if (c) selectValidRecord(c.getAttribute('data-id'))
  }
  function renderOption(r: DemoRecord) {
    return (
      <option key={r.id} value={r.id}>
        Record {r.id} ({describeClass(r)})
      </option>
    )
  }
  function renderCell(r: DemoRecord) {
    const k = verdicts[r.id]
    return (
      <span
        key={r.id}
        data-id={r.id}
        title={`Record ${r.id} (${describeClass(r)})`}
        className={[
          'cell',
          r.fraud ? 'cell-fraud' : 'cell-normal',
          r.id === selected ? 'cell-selected' : '',
          k === undefined ? '' : 'cell-revealed',
          x && t.has(r.id) ? 'cell-exposed' : '',
        ].join(' ')}
      >
        {k === undefined ? '' : k ? '✓' : '×'}
      </span>
    )
  }
  return (
    <div>
      <div className="flex items-center justify-between">
        <label htmlFor="record" className="text-sm text-mute">
          Pick a transaction
        </label>
        <button type="button" className="plain" aria-pressed={x} onClick={toggleExposed}>
          Most exposed
        </button>
      </div>
      <select id="record" value={selected} onChange={handleListChange} className="picker">
        {v.map(renderOption)}
      </select>
      <div className="cells" aria-hidden="true" onClick={handleCellClick}>
        {v.map(renderCell)}
      </div>
      <p className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-mute">
        <span>
          <i className="key cell-fraud" /> fraud
        </span>
        <span>
          <i className="key cell-normal" /> normal
        </span>
        <span>✓ × attacker right or wrong, once revealed</span>
      </p>
    </div>
  )
}
