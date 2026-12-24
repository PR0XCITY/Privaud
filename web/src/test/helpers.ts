import { readFileSync } from 'node:fs'

import type { AttackResult } from '../lib/rmia'
import {
  populationSchema,
  recordsSchema,
  summarySchema,
  type DemoData,
  type DemoRecord,
  type Epsilon,
} from '../lib/schema'

export function readAsset(n: string) {
  return JSON.parse(readFileSync(`public/assets/${n}.json`, 'utf8'))
}

export const DATA: DemoData = {
  records: recordsSchema.parse(readAsset('records')).records,
  population: populationSchema.parse(readAsset('population')).records,
  summary: summarySchema.parse(readAsset('summary')),
}

export function fakeAttack(r: DemoRecord, e: Epsilon): AttackResult {
  return {
    score: r.attack[e],
    target: 0.9,
    references: [0.5, 0.6, 0.7, 0.8],
    marginal: 0.77,
    ratio: 1.17,
    beaten: Math.round(300 * r.attack[e]),
    population: 300,
    milliseconds: 0.4,
  }
}
