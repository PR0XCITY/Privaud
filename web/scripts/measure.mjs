import { writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

import { Launcher } from 'chrome-launcher'
import lighthouse, { desktopConfig } from 'lighthouse'
import puppeteer from 'puppeteer-core'

import { startProductionServer } from './serve.mjs'

const COLD_RUNS = 5
const PREDICTIONS = 200
const OUT = fileURLToPath(new URL('../../results/summary/app_metrics.json', import.meta.url))

function compareNumbers(a, b) {
  return a - b
}

function summariseValues(v, d) {
  const s = [...v].sort(compareNumbers)
  function pickQuantile(q) {
    return Number(s[Math.min(s.length - 1, Math.ceil(q * s.length) - 1)].toFixed(d))
  }
  return { n: s.length, median: pickQuantile(0.5), p95: pickQuantile(0.95), max: pickQuantile(1) }
}

function readPageTimings() {
  function readMeasures(k) {
    return performance
      .getEntriesByType('measure')
      .filter(function startsWithKey(m) {
        return m.name.startsWith(k)
      })
      .map(function pairNameAndTime(m) {
        return [m.name, m.duration]
      })
  }
  return {
    paint: performance.getEntriesByName('first-contentful-paint')[0]?.startTime,
    loads: readMeasures('onnx-load-'),
    predictions: readMeasures('onnx-predict'),
    attacks: readMeasures('live-attack'),
  }
}

function setInputValue([k, v]) {
  const e = document.querySelector(k)
  const p = Object.getPrototypeOf(e)
  Object.getOwnPropertyDescriptor(p, 'value').set.call(e, v)
  e.dispatchEvent(new Event(e.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }))
}

function countPredictions() {
  return performance.getEntriesByName('live-attack').length
}

function hasMorePredictions(n) {
  return performance.getEntriesByName('live-attack').length > n
}

function throwOnPageProblem(p) {
  const v = []
  p.on('console', function recordConsoleProblem(m) {
    if (['error', 'warn'].includes(m.type())) v.push(m.text())
  })
  p.on('pageerror', function recordPageError(x) {
    v.push(String(x))
  })
  p.on('request', function recordExternalRequest(q) {
    const u = new URL(q.url())
    if (u.protocol.startsWith('http') && u.hostname !== '127.0.0.1') v.push(`external ${u.host}`)
  })
  return v
}

async function measureColdVisit(b, u, n) {
  const c = await b.createBrowserContext()
  const p = await c.newPage()
  const v = throwOnPageProblem(p)
  await p.goto(u, { waitUntil: 'load' })
  await p.waitForSelector('[data-testid="score-attack"]')
  const t = await p.evaluate('performance.now()')
  await p.waitForFunction(hasMorePredictions, {}, 0)
  const q = await p.evaluate('performance.now()')
  const w = []
  for (const k of ['1', '2']) {
    const i = await p.evaluate(countPredictions)
    await p.evaluate(setInputValue, ['#epsilon', k])
    await p.waitForFunction(hasMorePredictions, {}, i)
  }
  for (let i = 0; i < n; i += 1) {
    const j = await p.evaluate(countPredictions)
    await p.evaluate(setInputValue, ['#record', String((i % 199) + 2)])
    await p.waitForFunction(hasMorePredictions, { polling: 5 }, j + 1)
  }
  const m = await p.evaluate(readPageTimings)
  w.push(...v)
  await c.close()
  if (w.length) throw new Error(`page problems: ${[...new Set(w)].join(' | ')}`)
  return { ...m, ready: t, attacked: q }
}

async function scoreWithLighthouse(b, u, c) {
  const p = Number(new URL(b.wsEndpoint()).port)
  const o = { port: p, output: 'json', logLevel: 'error' }
  const r = await lighthouse(u, { ...o, onlyCategories: ['performance', 'best-practices'] }, c)
  const k = r.lhr.categories
  return {
    performance: Math.round(100 * k.performance.score),
    best_practices: Math.round(100 * k['best-practices'].score),
    largest_contentful_paint_ms: Math.round(r.lhr.audits['largest-contentful-paint'].numericValue),
    total_blocking_time_ms: Math.round(r.lhr.audits['total-blocking-time'].numericValue),
  }
}

function sumFileSizes(m, k) {
  let n = 0
  for (const f of m.values()) n += k === 'raw' ? f.size : f.body.length
  return n
}

async function measureProductionBuild() {
  const { server, files, url } = await startProductionServer()
  const b = await puppeteer.launch({ executablePath: Launcher.getFirstInstallation() })
  try {
    const v = []
    for (let i = 0; i < COLD_RUNS; i += 1) {
      v.push(await measureColdVisit(b, url, i === 0 ? PREDICTIONS : 0))
    }
    const first = []
    const later = []
    for (const r of v) {
      for (const [n, t] of r.loads) (n === 'onnx-load-eps_inf_target' ? first : later).push(t)
    }
    const o = {
      build_bytes: { raw: sumFileSizes(files, 'raw'), brotli: sumFileSizes(files, 'brotli') },
      first_load_ms: {
        first_contentful_paint: summariseValues(
          v.map(function takePaint(r) {
            return r.paint
          }),
          0,
        ),
        first_fraud_score_visible: summariseValues(
          v.map(function takeReady(r) {
            return r.ready
          }),
          0,
        ),
        first_live_attack_done: summariseValues(
          v.map(function takeAttacked(r) {
            return r.attacked
          }),
          0,
        ),
      },
      onnx_model_load_ms: {
        first_model_with_wasm_startup: summariseValues(first, 1),
        later_models: summariseValues(later, 1),
      },
      prediction_latency_ms: summariseValues(
        v[0].predictions.map(function takeDuration(r) {
          return r[1]
        }),
        2,
      ),
      live_attack_latency_ms: summariseValues(
        v[0].attacks.map(function takeAttackDuration(r) {
          return r[1]
        }),
        2,
      ),
      lighthouse: {
        desktop: await scoreWithLighthouse(b, url, desktopConfig),
        mobile: await scoreWithLighthouse(b, url),
      },
      environment: { browser: await b.version(), platform: process.platform },
      notes:
        'Local production build served over localhost with the vercel.json headers and brotli. ' +
        'Load times exclude real network latency; Lighthouse simulates its own throttling. ' +
        'Each cold visit uses a new browser context with an empty cache. ' +
        'A live attack is five forward passes plus the ranking; the population answers are cached.',
    }
    await writeFile(OUT, JSON.stringify(o, null, 2) + '\n')
    process.stdout.write(JSON.stringify(o, null, 2) + '\n')
  } finally {
    await b.close()
    server.close()
  }
}

await measureProductionBuild()
