import { readFileSync } from 'node:fs'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { loadDemoData } from '../lib/data'
import {
  EPSILONS,
  parseEpsilon,
  parseRecordId,
  parseSliderPosition,
  populationSchema,
  recordsSchema,
  summarySchema,
} from '../lib/schema'

function readAsset(n: string) {
  return JSON.parse(readFileSync(`public/assets/${n}.json`, 'utf8'))
}

afterEach(function restoreGlobals() {
  vi.unstubAllGlobals()
})

describe('shipped assets', function describeAssets() {
  it('parse and are balanced', function checkBalance() {
    const r = recordsSchema.parse(readAsset('records')).records
    expect(r).toHaveLength(200)
    expect(
      r.filter(function isFraud(v) {
        return v.fraud
      }),
    ).toHaveLength(100)
    expect(
      r.filter(function isMember(v) {
        return v.member
      }),
    ).toHaveLength(100)
    expect(populationSchema.parse(readAsset('population')).records).toHaveLength(300)
    expect(summarySchema.parse(readAsset('summary')).epsilons).toHaveLength(6)
  })

  it('include a model for every slider position', function checkModels() {
    for (const e of EPSILONS) {
      for (const m of ['target', 'ref1', 'ref2', 'ref3', 'ref4'])
        expect(readFileSync(`public/assets/models/eps_${e}_${m}.onnx`).length).toBeGreaterThan(1000)
    }
  })
})

type Break = [string, (r: ReturnType<typeof readAsset>) => void]

const BREAKS: Break[] = [
  [
    'a missing record',
    function dropRecord(r) {
      r.records.pop()
    },
  ],
  [
    'a score above one',
    function raiseScore(r) {
      r.records[0].attack.inf = 1.2
    },
  ],
  [
    'a short feature vector',
    function shortenFeatures(r) {
      r.records[3].features.pop()
    },
  ],
  [
    'a text feature',
    function corruptFeature(r) {
      r.records[3].features[0] = '1'
    },
  ],
  [
    'an unknown key',
    function addKey(r) {
      r.records[0].html = '<b>x</b>'
    },
  ],
  [
    'a duplicated id',
    function repeatId(r) {
      r.records[1].id = 1
    },
  ],
]

describe('invalid data', function describeInvalidData() {
  it.each(BREAKS)('rejects records with %s', function checkRejection(_, f) {
    const r = readAsset('records')
    f(r)
    expect(recordsSchema.safeParse(r).success).toBe(false)
  })

  it('rejects a broken summary and a failed request', async function checkLoader() {
    const s = readAsset('summary')
    delete s.epsilons[0].auprc
    expect(summarySchema.safeParse(s).success).toBe(false)
    vi.stubGlobal('fetch', async function failRequest() {
      return new Response('no', { status: 500 })
    })
    await expect(loadDemoData()).rejects.toThrow()
  })
})

describe('allowed values', function describeAllowedValues() {
  it.each(['3', '-1', '1.5', '', ' 1', '01', 1, null, 'inf'])(
    'slider rejects %j',
    function checkSlider(v) {
      expect(parseSliderPosition(v)).toBeNull()
    },
  )

  it.each(['0', '201', '999', '-1', '1e2', '', 7, null, '../1'])(
    'picker rejects %j',
    function checkPicker(v) {
      expect(parseRecordId(v)).toBeNull()
    },
  )

  it.each(['2', '5', 5, '', null, '__proto__'])('epsilon rejects %j', function checkEpsilon(v) {
    expect(parseEpsilon(v)).toBeNull()
  })

  it('accepts every allowed value', function checkAccepted() {
    expect(['0', '1', '2'].map(parseSliderPosition)).toEqual([...EPSILONS])
    expect(EPSILONS.map(parseEpsilon)).toEqual([...EPSILONS])
    expect(parseRecordId('200')).toBe(200)
  })
})
