import { z } from 'zod'

z.config({ jitless: true })

export const EPSILONS = ['inf', '10', '1'] as const
export const FAMILIES = ['mlp_plain', 'xgb_target', 'xgb_deep'] as const
export const OUTPUTS = ['full', 'rounded', 'label_only'] as const
export const POPULATION_COUNT = 300
export const REFERENCE_COUNT = 4
export const RECORD_COUNT = 200
const FEATURE_COUNT = 30

export type Epsilon = (typeof EPSILONS)[number]
export type Family = (typeof FAMILIES)[number]
export type OutputMode = (typeof OUTPUTS)[number]

const ALL_LEVELS = ['inf', '10', '5', '2', '1', '0.5'] as const
const count = z.number().int().positive()
const probability = z.number().min(0).max(1)
const estimate = z.strictObject({ mean: probability, std: probability })

const familyScores = z.strictObject({
  score: probability,
  full: probability,
  rounded: probability,
  label_only: probability,
})

const recordSchema = z.strictObject({
  id: z.number().int().min(1).max(RECORD_COUNT),
  fraud: z.boolean(),
  member: z.boolean(),
  features: z.array(z.number()).length(FEATURE_COUNT),
  attack: z.strictObject({
    inf: probability,
    '10': probability,
    '1': probability,
  }),
  vulnerability: z.number().min(-1).max(1).nullable(),
  families: z.strictObject({
    mlp_plain: familyScores,
    xgb_target: familyScores,
    xgb_deep: familyScores,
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

export const populationSchema = z.strictObject({
  records: z
    .array(
      z.strictObject({ fraud: z.boolean(), features: z.array(z.number()).length(FEATURE_COUNT) }),
    )
    .length(POPULATION_COUNT),
})

const levelSchema = z.strictObject({
  epsilon: z.enum(ALL_LEVELS),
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
  families: z
    .array(
      z.strictObject({
        family: z.enum(FAMILIES),
        auprc: estimate,
        fraud_auc: estimate,
        normal_auc: estimate,
        fraud_tpr_at_1pct_fpr: estimate,
      }),
    )
    .length(FAMILIES.length),
  audit: z.strictObject({
    canaries: count,
    settings: count,
    epsilons: z
      .array(
        z.strictObject({
          epsilon: z.enum(ALL_LEVELS),
          bound: z.number().min(0),
          corrected: z.number().min(0),
        }),
      )
      .length(ALL_LEVELS.length),
  }),
  worst: z
    .array(z.strictObject({ epsilon: z.enum(EPSILONS), records: count, auc: estimate }))
    .length(EPSILONS.length),
  outputs: z
    .array(
      z.strictObject({
        family: z.enum(FAMILIES),
        output: z.enum(OUTPUTS),
        auc: estimate,
        tpr: estimate,
      }),
    )
    .length(FAMILIES.length * OUTPUTS.length),
  settings: z.strictObject({
    offline_a: probability,
    clip_norm: z.number().positive(),
    delta: probability,
    epochs: count,
    batch_size: count,
    noise: z.strictObject({ '10': z.number().positive(), '1': z.number().positive() }),
    perturbations: count,
    sigma: z.strictObject({
      mlp_plain: z.number().positive(),
      xgb_target: z.number().positive(),
      xgb_deep: z.number().positive(),
    }),
    references: count,
    population: count,
    vulnerability_models: count,
    worst_share: probability,
    worst_seeds: count,
  }),
})

export type DemoRecord = z.infer<typeof recordSchema>
export type PrivacyLevel = z.infer<typeof levelSchema>
export type Summary = z.infer<typeof summarySchema>
export type PopulationRecord = z.infer<typeof populationSchema>['records'][number]
export type DemoData = {
  records: DemoRecord[]
  population: PopulationRecord[]
  summary: Summary
}

export function parseEpsilon(v: unknown): Epsilon | null {
  const e = EPSILONS.find(function isSameLabel(k) {
    return k === v
  })
  return e ?? null
}

export function parseSliderPosition(v: unknown): Epsilon | null {
  if (typeof v !== 'string' || !/^[0-2]$/.test(v)) return null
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

export function findById<T, K extends keyof T>(v: T[], k: K, x: T[K]): T {
  const r = v.find(function matchesKey(q) {
    return q[k] === x
  })
  if (!r) throw new Error('summary entry missing')
  return r
}

export function findMostExposedFraudMember(v: DemoRecord[]): DemoRecord {
  const m = v.filter(function isFraudMember(r) {
    return r.fraud && r.member
  })
  return sortByVulnerability(m)[0] ?? v[0]
}

export function sortByVulnerability(v: DemoRecord[]): DemoRecord[] {
  return [...v].sort(function compareExposure(a, b) {
    return (b.vulnerability ?? -1) - (a.vulnerability ?? -1) || a.id - b.id
  })
}
