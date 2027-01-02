// Run Slidev on one deck, or build all of them.
//   node scripts/decks.mjs dev <deck>
//   node scripts/decks.mjs build [deck...]
// Every deck is its own build, because each one needs its own --base. The PDF is rendered during the build
// (`download: true` in the theme) and in dark mode, the scheme the decks are designed in.
import { spawnSync } from 'node:child_process'
import { appendFileSync, existsSync, readdirSync, rmSync, statSync } from 'node:fs'
import { join } from 'node:path'

const [command, ...names] = process.argv.slice(2)
const all = readdirSync('.').filter((d) => existsSync(join(d, 'slides.md')))
const decks = names.length ? names : all
const unknown = decks.filter((d) => !all.includes(d))
if (!['dev', 'build'].includes(command) || unknown.length || (command === 'dev' && names.length !== 1)) {
  console.error(`usage: decks.mjs dev <deck> | build [deck...]\ndecks: ${all.join(', ')}`)
  process.exit(2)
}

const slidev = (...args) => {
  const { status } = spawnSync('pnpm', ['exec', 'slidev', ...args], { stdio: 'inherit' })
  if (status !== 0) process.exit(status ?? 1)
}
const megabytes = (path) => {
  const size = (p) => (statSync(p).isDirectory() ? readdirSync(p).reduce((s, f) => s + size(join(p, f)), 0) : statSync(p).size)
  return (size(path) / 1e6).toFixed(1)
}

if (command === 'dev') slidev(`${names[0]}/slides.md`)
else {
  const base = process.env.SLIDES_BASE ?? '/dtu_mlops/slides'
  const rows = ['| Deck | Build (s) | Output (MB) | PDF (MB) |', '| --- | --- | --- | --- |']
  for (const deck of decks) {
    const out = join('dist', deck)
    rmSync(out, { recursive: true, force: true })
    const start = Date.now()
    // --out is resolved from the deck folder.
    slidev('build', `${deck}/slides.md`, '--base', `${base}/${deck}/`, '--router-mode', 'hash', '--download', '--out', `../${out}`)
    const pdf = readdirSync(out).find((f) => f.endsWith('.pdf'))
    if (!pdf) {
      console.error(`${deck}: the build produced no PDF`)
      process.exit(1)
    }
    rows.push(`| ${deck} | ${Math.round((Date.now() - start) / 1000)} | ${megabytes(out)} | ${megabytes(join(out, pdf))} |`)
  }
  console.log(`\n${rows.join('\n')}`)
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, `${rows.join('\n')}\n`)
}
