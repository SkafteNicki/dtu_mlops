<!-- Two free ways to look: the GPU meter during two runs, and the profiler's list of the first one. All real output. -->
<script setup lang="ts">
import { U0, U4 } from './util'

const W = 400
const H = 92
const line = (u: number[][]) => u.map(([t, v], i) => `${i ? 'L' : 'M'}${(t / 10) * W + 44},${H - v * (H / 100) + 8}`).join(' ')
</script>

<template>
  <div class="two">
    <div>
      <h3>1. Look at the meter</h3>
      <div v-for="(r, i) in [{ u: U0, n: 'num_workers=0' }, { u: U4, n: 'num_workers=4' }]" :key="i" class="plot">
        <div class="name">GPU utilization, <code>{{ r.n }}</code></div>
        <svg viewBox="0 0 450 110" role="img" :aria-label="`GPU utilization over ten seconds with ${r.n}`">
          <path class="grid" :d="`M44,8 H444 M44,${H + 8} H444`" />
          <text x="38" y="12">100%</text><text x="38" :y="H + 6">0</text>
          <path class="u" :class="{ hl: !i }" :d="line(r.u)" />
        </svg>
      </div>
      <p>If you are using an experiment logger, good chance you are getting this for free :) In W&B it is under <b>System</b>.</p>
    </div>
    <div>
      <h3>2. Ask who took the time</h3>
      <slot />
    </div>
  </div>
</template>

<style scoped>
.two {
  display: grid;
  grid-template-columns: 1fr 1.08fr;
  gap: 2.4rem;
}
h3 {
  font-size: 1.5rem !important;
}
.name {
  margin-top: 0.3rem;
  font-size: 1.1rem;
}
svg {
  display: block;
  width: 100%;
}
.grid {
  fill: none;
  stroke: var(--line);
  stroke-width: 2px;
}
.u {
  fill: none;
  stroke: var(--outline);
  stroke-width: 4px;
  stroke-linejoin: round;
}
.hl {
  stroke: var(--accent);
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 17px;
  text-anchor: end;
  dominant-baseline: central;
}
p {
  margin-top: 0.4rem !important;
  font-size: 1.15rem;
}
</style>
