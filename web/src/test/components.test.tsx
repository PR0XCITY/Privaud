import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AnatomySection } from '../components/AnatomySection'
import { ExplainPanel } from '../components/ExplainPanel'
import { FindingsCards } from '../components/FindingsCards'
import { GameSection } from '../components/GameSection'
import { RecordPicker } from '../components/RecordPicker'
import { SwitchSection } from '../components/SwitchSection'
import { RichText } from '../components/Term'
import { buildSummaryValues } from '../lib/explain'
import { runLiveAttack } from '../lib/predictor'
import { sortByVulnerability } from '../lib/schema'
import { DATA, fakeAttack } from './helpers'

vi.mock('../lib/predictor', function mockPredictor() {
  return { runLiveAttack: vi.fn(), predictFraudScore: vi.fn() }
})

beforeEach(function resetAttack() {
  vi.mocked(runLiveAttack).mockImplementation(async function answer(e, r) {
    return fakeAttack(r, e)
  })
})

afterEach(function restoreTimers() {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('glossary', function describeGlossary() {
  it('opens on focus and closes on Escape', function checkKeyboard() {
    render(<RichText text="the [[RMIA]] attack" />)
    const b = screen.getByRole('button', { name: 'RMIA' })
    const t = document.getElementById(b.getAttribute('aria-describedby')!)!
    expect(t).not.toHaveClass('tip-open')
    fireEvent.focus(b)
    expect(t).toHaveClass('tip-open')
    fireEvent.keyDown(b, { key: 'Escape' })
    expect(t).not.toHaveClass('tip-open')
  })
})

describe('explain panel', function describePanel() {
  it.each([true, false])('starts open only on desktop (%s)', function checkOpen(w) {
    vi.stubGlobal('matchMedia', function answerMedia() {
      return { matches: w }
    })
    render(<ExplainPanel id="worst" values={buildSummaryValues(DATA, 'inf')} />)
    expect(screen.getByTestId('explain-worst')).toHaveProperty('open', w)
    expect(document.body).toHaveTextContent('Why it matters')
  })

  it('waits when numbers are missing', function checkWaiting() {
    render(<ExplainPanel id="gauge" values={{}} />)
    expect(document.body).toHaveTextContent('Waiting for the numbers')
  })
})

describe('anatomy', function describeAnatomy() {
  it('steps forward when the attack recomputes', async function checkSteps() {
    vi.useFakeTimers()
    const { rerender } = render(<AnatomySection signal="1" />)
    function readCurrent() {
      return screen.getAllByRole('listitem').findIndex(function isCurrent(l) {
        return l.getAttribute('aria-current') === 'step'
      })
    }
    expect(readCurrent()).toBe(0)
    await act(async function finishSteps() {
      vi.advanceTimersByTime(3000)
    })
    expect(readCurrent()).toBe(3)
    rerender(<AnatomySection signal="2" />)
    expect(readCurrent()).toBe(0)
  })
})

describe('record picker', function describePicker() {
  it('sorts and outlines the most exposed records', function checkSort() {
    render(<RecordPicker records={DATA.records} selected={1} verdicts={{}} onSelect={vi.fn()} />)
    expect(document.querySelectorAll('.cell-exposed')).toHaveLength(0)
    fireEvent.click(screen.getByRole('button', { name: 'Most exposed' }))
    expect(document.querySelectorAll('.cell-exposed')).toHaveLength(10)
    const c = document.querySelector('.cell')!
    expect(c.getAttribute('data-id')).toBe(String(sortByVulnerability(DATA.records)[0].id))
  })
})

describe('switches', function describeSwitches() {
  it('show the precomputed scores of each choice', function checkSwitches() {
    const r = DATA.records[0]
    render(<SwitchSection data={DATA} record={r} />)
    fireEvent.click(screen.getByRole('button', { name: 'XGBoost deep' }))
    fireEvent.click(screen.getByRole('button', { name: 'Label only' }))
    expect(screen.getByTestId('output-score')).toHaveTextContent(
      `${(100 * r.families.xgb_deep.label_only).toFixed(1)}%`,
    )
    expect(screen.getByTestId('explain-outputLabel')).toBeInTheDocument()
    expect(document.body).toHaveTextContent('do not run in your browser')
  })
})

describe('findings cards', function describeCards() {
  it('have one figure and one explainer each', function checkCards() {
    render(<FindingsCards data={DATA} />)
    for (const k of ['worst', 'families', 'defences']) {
      const c = within(screen.getByTestId(`card-${k}`))
      expect(c.getAllByRole('list')).toHaveLength(1)
      expect(c.getByTestId(`explain-${k}`)).toBeInTheDocument()
    }
  })
})

describe('game', function describeGameSection() {
  it('plays ten rounds, keeps score and resets', async function checkGame() {
    await act(async function mountGame() {
      render(<GameSection data={DATA} />)
    })
    for (let i = 0; i < 10; i += 1) {
      expect(screen.queryByTestId('round-result')).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: 'In' }))
      expect(screen.getByTestId('round-result')).toHaveTextContent('RMIA said')
      await act(async function goOn() {
        fireEvent.click(screen.getByRole('button', { name: /Next record|See the result/ }))
      })
    }
    expect(screen.getByTestId('game-over')).toHaveTextContent('You got 5 of 10')
    await act(async function reset() {
      fireEvent.click(screen.getByRole('button', { name: 'Reset game' }))
    })
    expect(screen.getByTestId('round')).toHaveTextContent('1')
    expect(screen.getByTestId('scoreboard')).toHaveTextContent('0/0')
  })
})
