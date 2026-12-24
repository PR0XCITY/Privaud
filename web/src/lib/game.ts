import { sortByVulnerability, type DemoRecord } from './schema'

export const ROUNDS = 10
const POOL_PER_SIDE = 20

export type Round = { member: boolean; visitor: boolean; attacker: boolean }

export function guessesIn(score: number): boolean {
  return score > 0.5
}

function shuffleRecords<T>(v: T[], random: () => number): T[] {
  const o = [...v]
  for (let i = o.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1))
    ;[o[i], o[j]] = [o[j], o[i]]
  }
  return o
}

export function pickGameRecords(v: DemoRecord[], random: () => number): DemoRecord[] {
  function pickSide(m: boolean): DemoRecord[] {
    const s = sortByVulnerability(
      v.filter(function isOnSide(r) {
        return r.member === m
      }),
    )
    return shuffleRecords(s.slice(0, POOL_PER_SIDE), random).slice(0, ROUNDS / 2)
  }
  return shuffleRecords([...pickSide(true), ...pickSide(false)], random)
}

export function countCorrect(v: Round[], k: 'visitor' | 'attacker'): number {
  return v.filter(function wasCorrect(r) {
    return r[k] === r.member
  }).length
}
