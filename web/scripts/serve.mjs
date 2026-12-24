import { readFile, readdir } from 'node:fs/promises'
import { createServer } from 'node:http'
import { extname, join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { brotliCompressSync, constants } from 'node:zlib'

const ROOT = fileURLToPath(new URL('..', import.meta.url))
const DIST = join(ROOT, 'dist')
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.woff2': 'font/woff2',
  '.onnx': 'application/octet-stream',
}
const COMPRESSED = new Set(['.html', '.js', '.css', '.json', '.svg', '.wasm'])

async function loadBuiltFiles() {
  const m = new Map()
  for (const d of await readdir(DIST, { recursive: true, withFileTypes: true })) {
    if (!d.isFile()) continue
    const p = join(d.parentPath, d.name)
    const b = await readFile(p)
    const x = extname(p)
    const c = COMPRESSED.has(x)
    const q = { params: { [constants.BROTLI_PARAM_QUALITY]: 5 } }
    m.set('/' + relative(DIST, p).split(sep).join('/'), {
      body: c ? brotliCompressSync(b, q) : b,
      type: TYPES[x] ?? 'application/octet-stream',
      compressed: c,
      size: b.length,
    })
  }
  return m
}

async function loadHeaderRules() {
  const c = JSON.parse(await readFile(join(ROOT, 'vercel.json'), 'utf8'))
  return c.headers.map(function compileRule(h) {
    return { pattern: new RegExp(`^${h.source}$`), headers: h.headers }
  })
}

export async function startProductionServer() {
  const [m, rs] = await Promise.all([loadBuiltFiles(), loadHeaderRules()])
  const s = createServer(function serveBuiltFile(q, r) {
    const p = new URL(q.url, 'http://127.0.0.1').pathname
    const f = m.get(p === '/' ? '/index.html' : p)
    for (const h of rs) {
      if (h.pattern.test(p)) for (const { key, value } of h.headers) r.setHeader(key, value)
    }
    if (!f) {
      r.writeHead(404).end()
      return
    }
    r.setHeader('Content-Type', f.type)
    if (f.compressed) r.setHeader('Content-Encoding', 'br')
    r.end(f.body)
  })
  await new Promise(function waitForPort(k) {
    s.listen(0, '127.0.0.1', k)
  })
  return { server: s, files: m, url: `http://127.0.0.1:${s.address().port}/` }
}
