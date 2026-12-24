import { describe, expect, it } from 'vitest'

import { countCorrect, pickGameRecords, ROUNDS } from '../lib/game'
import { buildAttackResult, buildPopulationRatios, estimateMarginal } from '../lib/rmia'
import { sortByVulnerability } from '../lib/schema'
import { DATA } from './helpers'

describe('rmia arithmetic', function describeArithmetic() {
  it('follows the published formula', function checkFormula() {
    expect(estimateMarginal([0.2, 0.4], 0.3)).toBeCloseTo(0.5 * (1.3 * 0.3 + 0.7))
    const r = buildAttackResult([0, 0, 0], true, [0.1, 0.5, 0.9, 5], 1, 0)
    expect(r.ratio).toBeCloseTo(1)
    expect(r.score).toBe(0.75)
    expect(buildPopulationRatios([[2], [2]], [false], 1)[0]).toBeCloseTo(1)
  })
})

describe('game records', function describeGame() {
  it('are half members and lean towards exposed records', function checkBalance() {
    for (let s = 1; s < 30; s += 1) {
      let x = s
      const g = pickGameRecords(DATA.records, function nextRandom() {
        x = (x * 16807) % 2147483647
        return x / 2147483647
      })
      expect(new Set(g).size).toBe(ROUNDS)
      expect(
        g.filter(function isMember(r) {
          return r.member
        }),
      ).toHaveLength(ROUNDS / 2)
      const m = sortByVulnerability(DATA.records)
      const k = Math.max(
        ...g.map(function rankOf(r) {
          return m.indexOf(r)
        }),
      )
      expect(k).toBeLessThan(DATA.records.length / 2)
    }
  })

  it('counts each side separately', function checkScore() {
    const v = [
      { member: true, visitor: true, attacker: false },
      { member: false, visitor: true, attacker: false },
    ]
    expect(countCorrect(v, 'visitor')).toBe(1)
    expect(countCorrect(v, 'attacker')).toBe(1)
  })
})
