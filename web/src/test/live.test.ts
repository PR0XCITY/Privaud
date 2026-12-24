// @vitest-environment node
import { readFileSync } from 'node:fs'

import * as ort from 'onnxruntime-web/wasm'
import { beforeAll, describe, expect, it } from 'vitest'

import { EXPLAINERS, type ExplainerId } from '../content/explainers'
import {
  buildFamilyValues,
  buildRecordValues,
  buildSummaryValues,
  fillTemplate,
  listPlaceholders,
} from '../lib/explain'
import { listModelNames } from '../lib/predictor'
import { buildAttackResult, buildPopulationRatios, type AttackResult } from '../lib/rmia'
import { EPSILONS, FAMILIES, OUTPUTS, type Epsilon } from '../lib/schema'
import { DATA } from './helpers'

const live = new Map<Epsilon, AttackResult[]>()
const SKIP_AT_INF = ['dialOn']

async function computeLogits(n: string, x: number[][]): Promise<number[]> {
  const s = await ort.InferenceSession.create(readFileSync(`public/assets/models/${n}.onnx`))
  const o = await s.run({
    features: new ort.Tensor('float32', Float32Array.from(x.flat()), [x.length, 30]),
  })
  return Array.from(o.logit.data as Float32Array)
}

function takeFeatures(r: { features: number[] }): number[] {
  return r.features
}

beforeAll(async function runEveryAttack() {
  ort.env.wasm.numThreads = 1
  const a = DATA.summary.settings.offline_a
  for (const e of EPSILONS) {
    const z: number[][] = []
    const p: number[][] = []
    for (const n of listModelNames(e)) {
      z.push(await computeLogits(n, DATA.records.map(takeFeatures)))
      p.push(await computeLogits(n, DATA.population.map(takeFeatures)))
    }
    const f = DATA.population.map(function takeClass(r) {
      return r.fraud
    })
    const q = buildPopulationRatios(p, f, a)
    live.set(
      e,
      DATA.records.map(function attackRecord(r, i) {
        const l = z.map(function takeLogit(m) {
          return m[i]
        })
        return buildAttackResult(l, r.fraud, q, a, 0.3)
      }),
    )
  }
})

describe('live RMIA', function describeLive() {
  it.each(EPSILONS)('matches Python within 1e-4 at epsilon %s', function checkScores(e) {
    for (const [i, r] of DATA.records.entries()) {
      expect(Math.abs(live.get(e)![i].score - r.attack[e])).toBeLessThan(1e-4)
    }
  })
})

function expectResolved(id: ExplainerId, v: Record<string, string>) {
  for (const k of listPlaceholders(id)) {
    if (k === 'epsilon' && v[k] === '∞') continue
    if (k === 'exposure' && v[k] === 'not measured') continue
    expect(v[k], `${id}.${k}`).toMatch(/\d/)
    expect(v[k], `${id}.${k}`).not.toMatch(/NaN|Infinity|undefined|null/)
  }
  const t = EXPLAINERS[id]
  expect(fillTemplate(t.see + t.how + t.why, v)).not.toMatch(/[{}…—]/)
}

describe('explainers', function describeExplainers() {
  it.each(EPSILONS)('resolve for every record at epsilon %s', function checkRecords(e) {
    const s = buildSummaryValues(DATA, e)
    for (const [i, r] of DATA.records.entries()) {
      const v = {
        ...s,
        ...buildRecordValues(r, {
          attack: live.get(e)![i],
          attackInf: live.get('inf')![i],
          score: { score: 0.2, milliseconds: 0.3 },
        }),
      }
      for (const f of FAMILIES) {
        for (const o of OUTPUTS) {
          const w = { ...v, ...buildFamilyValues(DATA, r, f, o) }
          for (const id of Object.keys(EXPLAINERS) as ExplainerId[]) {
            if (e === 'inf' && SKIP_AT_INF.includes(id)) continue
            for (const k of listPlaceholders(id)) if (!(k in w)) throw new Error(`${id} ${k}`)
          }
          if (o === 'full' || f === 'mlp_plain') {
            expectResolved('family', w)
            expectResolved(o === 'label_only' ? 'outputLabel' : 'outputProbability', w)
          }
        }
      }
      const q = { ...v, ...buildFamilyValues(DATA, r, 'mlp_plain', 'full') }
      for (const id of Object.keys(EXPLAINERS) as ExplainerId[]) {
        if (e === 'inf' && SKIP_AT_INF.includes(id)) continue
        expectResolved(id, q)
      }
    }
  })
})
