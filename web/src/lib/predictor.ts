import type { InferenceSession } from 'onnxruntime-web/wasm'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'

import type { Epsilon } from './schema'

type Runtime = typeof import('onnxruntime-web/wasm')

export type Prediction = { score: number; milliseconds: number }

let runtime: Promise<Runtime> | null = null
let queue: Promise<unknown> = Promise.resolve()
const sessions = new Map<Epsilon, Promise<InferenceSession>>()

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

async function createSession(e: Epsilon): Promise<InferenceSession> {
  const o = await getRuntime()
  const t = performance.now()
  const s = await o.InferenceSession.create(`/assets/models/eps_${e}.onnx`, {
    executionProviders: ['wasm'],
  })
  performance.measure(`onnx-load-${e}`, { start: t })
  return s
}

function getSession(e: Epsilon): Promise<InferenceSession> {
  const c = sessions.get(e)
  if (c) return c
  const p = createSession(e)
  sessions.set(e, p)
  p.catch(function forgetFailedSession() {
    sessions.delete(e)
  })
  return p
}

export function predictFraudScore(e: Epsilon, x: number[]): Promise<Prediction> {
  return runInOrder(async function runModel() {
    const o = await getRuntime()
    const s = await getSession(e)
    const t = performance.now()
    const r = await s.run({
      features: new o.Tensor('float32', Float32Array.from(x), [1, x.length]),
    })
    const z = Number(r.logit.data[0])
    const d = performance.now() - t
    performance.measure('onnx-predict', { start: t, duration: d })
    if (!Number.isFinite(z)) throw new Error('model returned a non-finite value')
    return { score: 1 / (1 + Math.exp(-z)), milliseconds: d }
  })
}
