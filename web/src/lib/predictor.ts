import type { InferenceSession } from 'onnxruntime-web/wasm'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'

import { buildAttackResult, buildPopulationRatios, type AttackResult } from './rmia'
import { REFERENCE_COUNT, type DemoRecord, type Epsilon, type PopulationRecord } from './schema'

type Runtime = typeof import('onnxruntime-web/wasm')

export type Prediction = { score: number; milliseconds: number }

let runtime: Promise<Runtime> | null = null
let queue: Promise<unknown> = Promise.resolve()
const sessions = new Map<string, Promise<InferenceSession>>()
const ratios = new Map<Epsilon, Promise<number[]>>()

export function listModelNames(e: Epsilon): string[] {
  const r = Array.from({ length: REFERENCE_COUNT }, function nameReference(_, i) {
    return `eps_${e}_ref${i + 1}`
  })
  return [`eps_${e}_target`, ...r]
}

async function startRuntime(): Promise<Runtime> {
  const o = await import('onnxruntime-web/wasm')
  o.env.wasm.numThreads = 1
  o.env.wasm.proxy = false
  o.env.wasm.wasmPaths = { wasm: wasmUrl }
  return o
}

function getRuntime(): Promise<Runtime> {
  runtime ??= startRuntime()
  return runtime
}

function runInOrder<T>(f: () => Promise<T>): Promise<T> {
  const p = queue.then(f, f)
  queue = p
  return p
}

async function createSession(n: string): Promise<InferenceSession> {
  const o = await getRuntime()
  const t = performance.now()
  const s = await o.InferenceSession.create(`/assets/models/${n}.onnx`, {
    executionProviders: ['wasm'],
  })
  performance.measure(`onnx-load-${n}`, { start: t })
  return s
}

function getSession(n: string): Promise<InferenceSession> {
  const c = sessions.get(n)
  if (c) return c
  const p = createSession(n)
  sessions.set(n, p)
  p.catch(function forgetFailedSession() {
    sessions.delete(n)
  })
  return p
}

async function computeLogits(s: InferenceSession, x: number[][]): Promise<number[]> {
  const o = await getRuntime()
  const r = await s.run({
    features: new o.Tensor('float32', Float32Array.from(x.flat()), [x.length, x[0].length]),
  })
  const z = Array.from(r.logit.data as Float32Array)
  if (!z.every(Number.isFinite)) throw new Error('model returned a non-finite value')
  return z
}

async function computePopulationRatios(
  e: Epsilon,
  p: PopulationRecord[],
  a: number,
): Promise<number[]> {
  const x = p.map(function takeFeatures(r) {
    return r.features
  })
  const z = []
  for (const n of listModelNames(e)) z.push(await computeLogits(await getSession(n), x))
  const f = p.map(function takeClass(r) {
    return r.fraud
  })
  return buildPopulationRatios(z, f, a)
}

function getPopulationRatios(e: Epsilon, p: PopulationRecord[], a: number): Promise<number[]> {
  const c = ratios.get(e)
  if (c) return c
  const v = computePopulationRatios(e, p, a)
  ratios.set(e, v)
  v.catch(function forgetFailedRatios() {
    ratios.delete(e)
  })
  return v
}

export function predictFraudScore(e: Epsilon, x: number[]): Promise<Prediction> {
  return runInOrder(async function runModel() {
    const s = await getSession(`eps_${e}_target`)
    const t = performance.now()
    const [z] = await computeLogits(s, [x])
    const d = performance.now() - t
    performance.measure('onnx-predict', { start: t, duration: d })
    return { score: 1 / (1 + Math.exp(-z)), milliseconds: d }
  })
}

export function runLiveAttack(
  e: Epsilon,
  r: DemoRecord,
  p: PopulationRecord[],
  a: number,
): Promise<AttackResult> {
  return runInOrder(async function attackRecord() {
    const s = []
    for (const n of listModelNames(e)) s.push(await getSession(n))
    const q = await getPopulationRatios(e, p, a)
    const t = performance.now()
    const z = []
    for (const m of s) z.push((await computeLogits(m, [r.features]))[0])
    const v = buildAttackResult(z, r.fraud, q, a, 0)
    const d = performance.now() - t
    performance.measure('live-attack', { start: t, duration: d })
    return { ...v, milliseconds: d }
  })
}
