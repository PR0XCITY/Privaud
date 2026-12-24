import { EXPLAINERS, type ExplainerId } from '../content/explainers'
import { ROUNDS } from './game'
import type { AttackResult } from './rmia'
import {
  findById,
  findPrivacyLevel,
  formatEpsilonLabel,
  type DemoData,
  type DemoRecord,
  type Epsilon,
  type Family,
  type OutputMode,
} from './schema'

export type ExplainerValues = Record<string, string>

export type LiveValues = {
  attack: AttackResult | null
  attackInf: AttackResult | null
  score: { score: number; milliseconds: number } | null
}

export const EXPOSED_COUNT = 10

export function formatPercent(v: number, d = 1): string {
  return `${(100 * v).toFixed(d)}%`
}

export function formatProbability(v: number): string {
  if (v > 0 && v < 0.0001) return 'less than 0.01%'
  if (v < 1 && v > 0.9999) return 'more than 99.99%'
  return formatPercent(v, 2)
}

export function describeReturnedValue(v: number, m: OutputMode): string {
  return m === 'rounded' ? v.toFixed(2) : v.toFixed(6)
}

export function buildSummaryValues(d: DemoData, e: Epsilon): ExplainerValues {
  const s = d.summary
  const c = s.settings
  const n = findPrivacyLevel(s, 'inf')
  const l = findPrivacyLevel(s, e)
  const t = l['tpr_at_0.1pct_fpr']
  const a = findById(s.audit.epsilons, 'epsilon', e)
  const [m, x, p] = s.families
  function readDefence(o: OutputMode): string {
    return s.outputs
      .filter(function isPlainNetwork(q) {
        return q.family === 'mlp_plain' && q.output === o
      })[0]
      .auc.mean.toFixed(2)
  }
  const v: ExplainerValues = {
    recordCount: String(d.records.length),
    memberCount: String(
      d.records.filter(function isMember(r) {
        return r.member
      }).length,
    ),
    exposedCount: String(EXPOSED_COUNT),
    vulnerabilityModels: String(c.vulnerability_models),
    featureCount: String(d.records[0].features.length),
    epsilon: formatEpsilonLabel(e),
    seeds: String(s.seeds),
    epochs: String(c.epochs),
    batchSize: c.batch_size.toLocaleString('en-GB'),
    paperReferences: String(c.references),
    paperPopulation: c.population.toLocaleString('en-GB'),
    auprcInf: n.auprc.mean.toFixed(3),
    auprcSelected: l.auprc.mean.toFixed(3),
    auprcSpread: l.auprc.std.toFixed(3),
    auprcStrongest: findPrivacyLevel(s, '0.5').auprc.mean.toFixed(3),
    fraudAucInf: n.fraud_auc.mean.toFixed(2),
    fraudAucTen: findPrivacyLevel(s, '10').fraud_auc.mean.toFixed(2),
    fraudAucSelected: l.fraud_auc.mean.toFixed(2),
    normalAucInf: n.normal_auc.mean.toFixed(2),
    fraudTprInf: formatPercent(n.fraud_tpr_at_1pct_fpr.mean),
    tprPercent: formatPercent(t.mean, 3),
    tprSpread: formatPercent(t.std, 3),
    timesBetter: (t.mean / 0.001).toFixed(1),
    canaries: s.audit.canaries.toLocaleString('en-GB'),
    auditSettings: String(s.audit.settings),
    auditBoundSelected: a.bound.toFixed(2),
    auditCorrectedSelected: a.corrected.toFixed(2),
    worstAucInf: findById(s.worst, 'epsilon', 'inf').auc.mean.toFixed(2),
    worstAucTen: findById(s.worst, 'epsilon', '10').auc.mean.toFixed(2),
    worstRecords: String(findById(s.worst, 'epsilon', 'inf').records),
    worstShare: formatPercent(c.worst_share, 0),
    worstSeeds: String(c.worst_seeds),
    familyAucMlp: m.fraud_auc.mean.toFixed(2),
    familyAucTuned: x.fraud_auc.mean.toFixed(2),
    familyAucDeep: p.fraud_auc.mean.toFixed(2),
    familyAuprcMlp: m.auprc.mean.toFixed(2),
    familyAuprcTuned: x.auprc.mean.toFixed(2),
    familyAuprcDeep: p.auprc.mean.toFixed(2),
    defenceFull: readDefence('full'),
    defenceRounded: readDefence('rounded'),
    defenceLabel: readDefence('label_only'),
    gameRounds: String(ROUNDS),
    perturbations: String(c.perturbations),
  }
  if (e === 'inf') return v
  return {
    ...v,
    clipNorm: String(c.clip_norm),
    noise: c.noise[e].toFixed(2),
    delta: c.delta.toFixed(6),
    epsilonFactor: Math.exp(Number(e)).toLocaleString('en-GB', { maximumFractionDigits: 1 }),
  }
}

export function buildRecordValues(r: DemoRecord, l: LiveValues): ExplainerValues {
  const v: ExplainerValues = {
    recordId: String(r.id),
    exposure: r.vulnerability === null ? 'not measured' : r.vulnerability.toFixed(2),
  }
  if (l.attack) {
    const a = l.attack
    v.targetConfidence = a.target.toFixed(4)
    v.referenceConfidences = a.references
      .map(function formatConfidence(c) {
        return c.toFixed(4)
      })
      .join(', ')
    v.referenceCount = String(a.references.length)
    v.marginal = a.marginal.toFixed(4)
    v.ratio = a.ratio.toFixed(3)
    v.populationCount = String(a.population)
    v.beaten = String(a.beaten)
    v.attackPercent = formatPercent(a.score)
    v.attackMs = a.milliseconds.toFixed(1)
  }
  if (l.attackInf) v.attackPercentInf = formatPercent(l.attackInf.score)
  if (l.score) {
    v.fraudPercent = formatProbability(l.score.score)
    v.scoreMs = l.score.milliseconds.toFixed(1)
  }
  return v
}

export function buildFamilyValues(
  d: DemoData,
  r: DemoRecord,
  f: Family,
  o: OutputMode,
): ExplainerValues {
  const s = d.summary
  const q = r.families[f]
  const g = findById(s.families, 'family', f)
  const w = s.outputs.filter(function isSelected(k) {
    return k.family === f && k.output === o
  })[0]
  return {
    returnedValue: describeReturnedValue(q.score, o),
    outputPercent: formatPercent(q[o]),
    outputAuc: w.auc.mean.toFixed(2),
    sigma: String(s.settings.sigma[f]),
    keptCount: String(Math.round(q.label_only * s.settings.perturbations)),
    familyScore: formatProbability(q.score),
    familyAuprc: g.auprc.mean.toFixed(2),
    familyAuc: g.fraud_auc.mean.toFixed(2),
  }
}

export function pickDialExplainer(e: Epsilon): ExplainerId {
  return e === 'inf' ? 'dialOff' : 'dialOn'
}

export function listPlaceholders(id: ExplainerId): string[] {
  const x = EXPLAINERS[id]
  return Array.from(`${x.see} ${x.how} ${x.why}`.matchAll(/\{(\w+)\}/g), function takeName(m) {
    return m[1]
  })
}

export function fillTemplate(t: string, v: ExplainerValues): string {
  return t.replace(/\{(\w+)\}/g, function readValue(_, k: string) {
    return v[k] ?? '…'
  })
}
