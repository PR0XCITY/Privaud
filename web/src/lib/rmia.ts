export type AttackResult = {
  score: number
  target: number
  references: number[]
  marginal: number
  ratio: number
  beaten: number
  population: number
  milliseconds: number
}

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z))
}

export function trueLabelConfidence(logit: number, fraud: boolean): number {
  return sigmoid(fraud ? logit : -logit)
}

export function averageOf(v: number[]): number {
  let t = 0
  for (const x of v) t += x
  return t / v.length
}

export function estimateMarginal(references: number[], a: number): number {
  return 0.5 * ((1 + a) * averageOf(references) + (1 - a))
}

export function computeRatio(target: number, references: number[], a: number): number {
  return target / estimateMarginal(references, a)
}

export function scoreAgainstPopulation(ratio: number, population: number[]): number {
  let n = 0
  for (const r of population) if (r < ratio) n += 1
  return n
}

export function buildAttackResult(
  logits: number[],
  fraud: boolean,
  population: number[],
  a: number,
  milliseconds: number,
): AttackResult {
  const [target, ...references] = logits.map(function toConfidence(z) {
    return trueLabelConfidence(z, fraud)
  })
  const ratio = computeRatio(target, references, a)
  const beaten = scoreAgainstPopulation(ratio, population)
  return {
    score: beaten / population.length,
    target,
    references,
    marginal: estimateMarginal(references, a),
    ratio,
    beaten,
    population: population.length,
    milliseconds,
  }
}

export function buildPopulationRatios(logits: number[][], fraud: boolean[], a: number): number[] {
  return fraud.map(function ratioOfRecord(f, i) {
    const [t, ...r] = logits.map(function confidenceOfModel(m) {
      return trueLabelConfidence(m[i], f)
    })
    return computeRatio(t, r, a)
  })
}
