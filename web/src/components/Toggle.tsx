type Props<T extends string> = {
  label: string
  options: readonly T[]
  names: Record<T, string>
  value: T
  onChange: (v: T) => void
}

export function Toggle<T extends string>({ label, options, names, value, onChange }: Props<T>) {
  function renderOption(k: T) {
    function select() {
      onChange(k)
    }
    return (
      <button key={k} type="button" aria-pressed={k === value} onClick={select}>
        {names[k]}
      </button>
    )
  }
  return (
    <div className="toggle w-fit flex-wrap" role="group" aria-label={label}>
      {options.map(renderOption)}
    </div>
  )
}
