import { readFileSync } from 'node:fs'

import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { App, Dashboard } from '../App'
import { predictFraudScore, runLiveAttack } from '../lib/predictor'
import { EPSILONS, findMostExposedFraudMember } from '../lib/schema'
import { DATA, fakeAttack } from './helpers'

vi.mock('../lib/predictor', function mockPredictor() {
  return { predictFraudScore: vi.fn(), runLiveAttack: vi.fn() }
})

beforeEach(function resetPredictor() {
  vi.mocked(predictFraudScore).mockResolvedValue({ score: 0.25, milliseconds: 0.1 })
  vi.mocked(runLiveAttack).mockImplementation(async function answer(e, r) {
    return fakeAttack(r, e)
  })
})

afterEach(function restoreMocks() {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

async function renderDashboard() {
  await act(async function mountDashboard() {
    render(<Dashboard data={DATA} />)
  })
}

async function changeInput(k: string, v: string) {
  await act(async function applyChange() {
    fireEvent.change(document.querySelector(k)!, { target: { value: v } })
  })
}

function readGauges() {
  return Array.from(document.querySelectorAll('figure svg[role="meter"]')).map(
    function readGaugeValue(g) {
      return Number(g.getAttribute('aria-valuenow'))
    },
  )
}

describe('dashboard', function describeDashboard() {
  it.each(
    EPSILONS.map(function pairWithIndex(e, i) {
      return [e, i] as const
    }),
  )('renders all 200 records at epsilon %s', async function renderEveryRecord(e, i) {
    await renderDashboard()
    await changeInput('#epsilon', String(i))
    for (const r of DATA.records) {
      await changeInput('#record', String(r.id))
      expect(readGauges()).toEqual([Math.round(100 * r.attack.inf), Math.round(100 * r.attack[e])])
      expect(screen.getByTestId('score-attack')).toHaveTextContent('25.00%')
      expect(screen.getByTestId('score-dial')).toHaveTextContent('25.00%')
      expect(vi.mocked(predictFraudScore)).toHaveBeenCalledWith(e, r.features)
    }
  })

  it('hides membership until revealed, then keeps score', async function checkReveal() {
    await renderDashboard()
    expect(screen.queryByTestId('answer')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Reveal' }))
    const r = findMostExposedFraudMember(DATA.records)
    expect(document.querySelector('#record')).toHaveValue(String(r.id))
    expect(r.fraud && r.member).toBe(true)
    expect(screen.getByTestId('answer')).toHaveTextContent(
      r.member ? 'It was in training.' : 'It was not in training.',
    )
    expect(screen.getByTestId('answer')).toHaveTextContent(
      r.attack.inf > 0.5 === r.member ? 'right' : 'wrong',
    )
    expect(screen.getByTestId('tally')).toHaveTextContent('of 1')
    await changeInput('#record', String(r.id === 2 ? 3 : 2))
    expect(screen.queryByTestId('answer')).toBeNull()
  })

  it('ignores a slider value outside the allowed set', async function checkSliderGuard() {
    await renderDashboard()
    const s = document.querySelector<HTMLInputElement>('#epsilon')!
    s.removeAttribute('max')
    await changeInput('#epsilon', '3')
    expect(screen.getByTestId('epsilon')).toHaveTextContent('ε = ∞')
    s.type = 'text'
    await changeInput('#epsilon', '../5')
    expect(screen.getByTestId('epsilon')).toHaveTextContent('ε = ∞')
  })

  it('shows loading, then a plain message if a model fails', async function checkModelStates() {
    let fail: (x: Error) => void = function doNothing() {}
    vi.mocked(predictFraudScore).mockImplementation(function waitForFailure() {
      return new Promise(function holdPrediction(_, k) {
        fail = k
      })
    })
    const c = vi.spyOn(console, 'error').mockImplementation(function muteConsole() {})
    await renderDashboard()
    expect(screen.getAllByText('Loading model')).toHaveLength(2)
    await act(async function rejectPrediction() {
      fail(new Error('secret detail'))
    })
    expect(screen.getByRole('alert')).toHaveTextContent('The model could not run')
    expect(document.body).not.toHaveTextContent('secret detail')
    expect(c).toHaveBeenCalled()
  })
})

describe('app loading', function describeLoading() {
  it('shows a generic card for invalid data', async function checkErrorCard() {
    const c = vi.spyOn(console, 'error').mockImplementation(function muteConsole() {})
    vi.stubGlobal('fetch', async function returnBadJson() {
      return Response.json({ records: 'secret detail' })
    })
    render(<App />)
    expect(await screen.findByRole('alert')).toHaveTextContent('The demo could not start')
    expect(document.body).not.toHaveTextContent('secret detail')
    expect(c).toHaveBeenCalled()
  })

  it('loads the shipped assets', async function checkHappyPath() {
    vi.stubGlobal('fetch', async function readShippedAsset(p: string) {
      return new Response(readFileSync(`public${p}`, 'utf8'))
    })
    render(<App />)
    expect(await screen.findAllByRole('meter')).toHaveLength(3)
    expect(screen.getByRole('heading', { level: 1 })).toBeInTheDocument()
  })
})
