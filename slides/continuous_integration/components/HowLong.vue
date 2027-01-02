<!-- How long a bug stays hidden, on a log axis from a tenth of a second to ten years. -->
<script setup lang="ts">
const ROWS = [
  { who: 'ruff, on every commit', sub: 'pre-commit', s: 0.5, t: '0.5 seconds' },
  { who: 'pytest, on your laptop', sub: 'if you remember to run it', s: 2.5, t: '2.5 seconds' },
  { who: 'GitHub Actions, on every push', sub: '36 checks of TorchMetrics', s: 508, t: '8 minutes' },
  { who: 'Your group, on Monday', sub: 'git pull', s: 65 * 3600, t: '3 days' },
  { who: 'Knight Capital', sub: '2005 to 2012', s: 7 * 365 * 86400, t: '7 years', hot: true },
]
const x0 = 300
const w = 455
const x = (s: number) => x0 + (w * (Math.log10(s) + 1)) / (Math.log10(7 * 365 * 86400) + 1)
</script>

<template>
  <svg class="long" viewBox="0 0 877 340" role="img" aria-label="Time until a bug is found, log scale. Ruff at the commit: half a second. Pytest on a laptop: 2.5 seconds. GitHub Actions: 8 minutes. The group on Monday: 3 days. Knight Capital: 7 years.">
    <g v-for="(r, i) in ROWS" :key="i" :transform="`translate(0 ${i * 68})`">
      <text class="who" x="0" y="20">{{ r.who }}</text>
      <text class="sub" x="0" y="44">{{ r.sub }}</text>
      <rect :class="{ hot: r.hot }" :x="x0" y="8" :width="x(r.s) - x0" height="38" />
      <text class="t" :class="{ hot: r.hot }" :x="x(r.s) + 12" y="28">{{ r.t }}</text>
    </g>
  </svg>
</template>

<style scoped>
.long {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.who {
  font-size: 21px;
  font-weight: 600;
}
.sub {
  fill: var(--muted);
  font-size: 17px;
}
.t {
  font-size: 23px;
  font-weight: 700;
}
rect {
  fill: var(--outline);
}
rect.hot,
.t.hot {
  fill: var(--accent);
}
</style>
