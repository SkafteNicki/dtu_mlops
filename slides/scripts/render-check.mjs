// Render a built deck and look for what overflows silently in Slidev.
//   pnpm build <deck> && pnpm check <deck> [--light]
// Writes one PNG per slide (last click state, plus the first when they differ) and a contact sheet to
// <deck>/.render/<scheme>/, and fails on: content outside the slide, content under the logo or the footline,
// broken images, unrendered components, and text too small for the back row.
import { createServer } from 'node:http'
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { extname, join } from 'node:path'
import { chromium } from 'playwright-chromium'

const args = process.argv.slice(2)
const scheme = args.includes('--light') ? 'light' : 'dark'
const deck = args.find((a) => !a.startsWith('--'))
const dist = join('dist', deck ?? '')
if (!deck || !existsSync(join(dist, 'index.html'))) {
  console.error('usage: render-check.mjs <deck> [--light]   (build the deck first)')
  process.exit(2)
}

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.json': 'application/json', '.woff2': 'font/woff2' }
const base = `${process.env.SLIDES_BASE ?? '/dtu_mlops/slides'}/${deck}/`
const server = createServer((req, res) => {
  const path = decodeURIComponent(req.url.split('?')[0])
  const file = join(dist, path.startsWith(base) ? path.slice(base.length) || 'index.html' : '404')
  if (!existsSync(file) || statSync(file).isDirectory()) return res.writeHead(404).end()
  res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' }).end(readFileSync(file))
}).listen(0, '127.0.0.1')
await new Promise((resolve) => server.once('listening', resolve))

const out = join(deck, '.render', scheme)
rmSync(out, { recursive: true, force: true })
mkdirSync(out, { recursive: true })

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 980, height: 551 }, colorScheme: scheme, deviceScaleFactor: 1.5 })
await page.addInitScript((s) => localStorage.setItem('slidev-color-schema', s), scheme)
const problems = []
let where = 'load'
page.on('pageerror', (e) => !e.message.includes('WakeLock') && problems.push(`${where}: script error: ${e.message}`))
page.on('console', (m) => m.type() === 'error' && problems.push(`${where}: console error: ${m.text()}`))
page.on('response', (r) => r.status() >= 400 && problems.push(`${where}: ${r.status()} ${r.url()}`))

const url = `http://127.0.0.1:${server.address().port}${base}`
// Production builds keep the nav state in Vue's app context only.
await page.addInitScript(() => {
  window.deckNav = () => {
    const app = document.querySelector('#app')?.__vue_app__
    return app?._context.provides['$$slidev-context']?.nav
  }
})
await page.goto(`${url}#/1`)
await page.waitForFunction(() => window.deckNav()?.total > 0)
const total = await page.evaluate(() => window.deckNav().total)

const inspect = (n) =>
  page.evaluate((n) => {
    const slide = [...document.querySelectorAll(`.slidev-page-${n}`)].find((e) => e.getBoundingClientRect().width > 0)
    const layout = slide?.querySelector('.slidev-layout')
    if (!layout) return ['slide did not render']
    const found = new Set()
    const S = layout.getBoundingClientRect()
    const scale = S.width / 980
    const logo = slide.querySelector('.chrome .dtu-logo')?.getBoundingClientRect()
    const foot = layout.querySelector('.footline')
    const hits = (a, b) => a.left < b.right - 1 && a.right > b.left + 1 && a.top < b.bottom - 1 && a.bottom > b.top + 1
    const visible = (el) => {
      for (let e = el; e && e !== slide; e = e.parentElement) {
        const c = getComputedStyle(e)
        if (c.display === 'none' || c.visibility === 'hidden' || c.opacity === '0') return false
      }
      return true
    }
    const walker = document.createTreeWalker(layout, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT)
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const text = node.nodeType === 3
      const el = text ? node.parentElement : node
      if (text ? !node.data.trim() : !['IMG', 'VIDEO', 'CANVAS', 'RECT', 'CIRCLE', 'POLYGON'].includes(node.nodeName.toUpperCase()) && !node.nodeName.includes('-')) continue
      if (el.closest('style, script, .katex-mathml, defs, title') || !visible(el)) continue
      if (!text && node.nodeName.includes('-') && !customElements.get(node.nodeName.toLowerCase())) {
        found.add(`unknown component <${node.nodeName.toLowerCase()}>`)
        continue
      }
      if (node.nodeName === 'IMG' && node.complete && !node.naturalWidth) found.add(`broken image ${node.getAttribute('src')}`)
      const range = document.createRange()
      if (text) range.selectNodeContents(node)
      const rects = text ? [...range.getClientRects()] : [node.getBoundingClientRect()]
      const name = text ? `"${node.data.trim().slice(0, 40)}"` : `<${node.nodeName.toLowerCase()}>`
      for (const r of rects) {
        if (r.width < 1 || r.height < 1) continue
        if (r.left < S.left - 1 || r.right > S.right + 1 || r.top < S.top - 1 || r.bottom > S.bottom + 1) found.add(`outside the slide: ${name}`)
        if (logo && hits(r, logo)) found.add(`under the logo: ${name}`)
        if (foot && !foot.contains(el) && hits(r, foot.getBoundingClientRect())) found.add(`collides with the footline: ${name}`)
      }
      if (text && rects.length) {
        const svg = el.closest('svg')
        const k = svg?.getScreenCTM ? svg.getScreenCTM().a / scale : 1
        const px = parseFloat(getComputedStyle(el).fontSize) * (svg ? k : 1)
        const limit = el.closest('.footline, .sources, .pageno') ? 11.5 : 13
        if (px < limit) found.add(`text too small (${px.toFixed(1)}px): ${name}`)
      }
    }
    return [...found]
  }, n)

const shots = []
for (let n = 1; n <= total; n++) {
  where = `slide ${n}`
  await page.goto(`${url}#/${n}`)
  await page.waitForTimeout(450)
  await page.evaluate(() => document.fonts.ready)
  const clicks = await page.evaluate(() => window.deckNav().clicksTotal)
  const id = String(n).padStart(2, '0')
  if (clicks > 0) {
    await page.screenshot({ path: join(out, `${id}-start.png`) })
    for (const p of await inspect(n)) problems.push(`${where} (before clicks): ${p}`)
    await page.goto(`${url}#/${n}?clicks=${clicks}`)
    await page.waitForTimeout(450)
  }
  const file = `${id}.png`
  await page.screenshot({ path: join(out, file) })
  shots.push(file)
  for (const p of await inspect(n)) problems.push(`${where}: ${p}`)
}

const cells = shots.map((f, i) => `<figure><img src="data:image/png;base64,${readFileSync(join(out, f)).toString('base64')}"><figcaption>${i + 1}</figcaption></figure>`)
const PER_SHEET = 12
for (let i = 0; i < cells.length; i += PER_SHEET) {
  await page.setViewportSize({ width: 1500, height: 400 })
  await page.setContent(`<style>body{margin:8px;display:grid;grid-template-columns:repeat(3,1fr);gap:8px;background:#777;font:16px sans-serif;color:#fff}figure{margin:0}img{width:100%;display:block}</style>${cells.slice(i, i + PER_SHEET).join('')}`)
  await page.screenshot({ path: join(out, `sheet-${i / PER_SHEET + 1}.png`), fullPage: true })
}
await browser.close()
server.close()

const unique = [...new Set(problems)]
writeFileSync(join(out, 'problems.txt'), unique.join('\n'))
console.log(`${deck}: ${total} slides, ${scheme}, rendered to ${out}`)
if (unique.length) {
  console.error(unique.join('\n'))
  process.exit(1)
}
console.log('no layout problems')
