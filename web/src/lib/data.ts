import { populationSchema, recordsSchema, summarySchema, type DemoData } from './schema'

async function fetchLocalJson(p: string): Promise<unknown> {
  const r = await fetch(p)
  if (!r.ok) throw new Error(`request for ${p} failed with ${r.status}`)
  return r.json()
}

export async function loadDemoData(): Promise<DemoData> {
  const [a, b, c] = await Promise.all([
    fetchLocalJson('/assets/records.json'),
    fetchLocalJson('/assets/summary.json'),
    fetchLocalJson('/assets/population.json'),
  ])
  return {
    records: recordsSchema.parse(a).records,
    summary: summarySchema.parse(b),
    population: populationSchema.parse(c).records,
  }
}
