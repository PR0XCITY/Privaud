import { z } from 'zod'

z.config({ jitless: true })

export const EPSILONS = ['inf', '5', '1', '0.5'] as const
export const RECORD_COUNT = 200
const FEATURE_COUNT = 30

export type Epsilon = (typeof EPSILONS)[number]

const probability = z.number().min(0).max(1)
const estimate = z.strictObject({ mean: probability, std: probability })

const recordSchema = z.strictObject({
  id: z.number().int().min(1).max(RECORD_COUNT),
  fraud: z.boolean(),
  member: z.boolean(),
  features: z.array(z.number()).length(FEATURE_COUNT),
  attack: z.strictObject({
    inf: probability,
    '5': probability,
    '1': probability,
    '0.5': probability,
  }),
})

function checkRecordIdsAreSequential(v: { id: number }[]): boolean {
  return v.every(function matchesPosition(r, i) {
    return r.id === i + 1
  })
}

export const recordsSchema = z.strictObject({
  seed: z.number().int(),
  records: z.array(recordSchema).length(RECORD_COUNT).refine(checkRecordIdsAreSequential),
})

const levelSchema = z.strictObject({
  epsilon: z.enum(['inf', '10', '5', '2', '1', '0.5']),
  auprc: estimate,
  fraud_recall_at_1pct_fpr: estimate,
  'tpr_at_0.1pct_fpr': estimate,
  fraud_auc: estimate,
  normal_auc: estimate,
  fraud_tpr_at_1pct_fpr: estimate,
  normal_tpr_at_1pct_fpr: estimate,
  class_auc_p: probability,
  class_tpr_p: probability,
})

export const summarySchema = z.strictObject({
  attack: z.literal('rmia'),
  seeds: z.number().int().positive(),
  epsilons: z.array(levelSchema).length(6),
})

export type DemoRecord = z.infer<typeof recordSchema>
export type PrivacyLevel = z.infer<typeof levelSchema>
export type Summary = z.infer<typeof summarySchema>
export type DemoData = { records: DemoRecord[]; summary: Summary }

export function parseEpsilon(v: unknown): Epsilon | null {
  const e = EPSILONS.find(function isSameLabel(k) {
    return k === v
  })
  return e ?? null
}

export function parseSliderPosition(v: unknown): Epsilon | null {
  if (typeof v !== 'string' || !/^[0-3]$/.test(v)) return null
  return EPSILONS[Number(v)]
}

export function parseRecordId(v: unknown): number | null {
  if (typeof v !== 'string' || !/^[1-9]\d{0,2}$/.test(v)) return null
  const n = Number(v)
  return n <= RECORD_COUNT ? n : null
}

export function findPrivacyLevel(s: Summary, e: string): PrivacyLevel {
  const v = s.epsilons.find(function isSameLevel(k) {
    return k.epsilon === e
  })
  if (!v) throw new Error('privacy level missing from summary')
  return v
}

export function formatEpsilonLabel(e: string): string {
  return e === 'inf' ? '∞' : e
}
