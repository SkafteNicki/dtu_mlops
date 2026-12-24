<!-- Load test of the API: users against median and 99th percentile response time. Both axes are categories / linear. -->
<script setup lang="ts">
defineProps<{ step: number }>()
// src: lab/load.py, one server process, small photos, users without pauses, 4 s each
const D = [
  { u: 1, p50: 9, p99: 33 },
  { u: 2, p50: 13, p99: 22 },
  { u: 4, p50: 20, p99: 33 },
  { u: 8, p50: 39, p99: 80 },
  { u: 16, p50: 63, p99: 265 },
  { u: 32, p50: 75, p99: 1286 },
  { u: 64, p50: 209, p99: 2080 },
]
const MAX = Math.max(...D.map((d) => d.p99)) * 1.06
const X = (i: number) => 70 + i * 82
const Y = (v: number) => 410 - (v / MAX) * 385
const path = (k: 'p50' | 'p99') => `M${D.map((d, i) => `${X(i)},${Y(d[k]).toFixed(1)}`).join(' L')}`
const last = D[D.length - 1]
</script>

<template>
  <svg viewBox="0 0 660 480" role="img" aria-label="With more users at the same time the median grows, and the slowest one percent waits much longer">
    <path class="axis" d="M46,410 H590" />
    <g v-for="(d, i) in D" :key="d.u">
      <text class="tick" :x="X(i)" y="434">{{ d.u }}</text>
      <circle class="p50" :cx="X(i)" :cy="Y(d.p50)" r="6" />
      <circle v-if="step > 0" class="p99" :cx="X(i)" :cy="Y(d.p99)" r="6" />
    </g>
    <path class="p50 line" :d="path('p50')" />
    <path v-if="step > 0" class="p99 line" :d="path('p99')" />
    <text class="lab" :x="X(D.length - 1) + 14" :y="Y(last.p50)">0.2 s</text>
    <text v-if="step > 0" class="lab hot" :x="X(D.length - 1) + 14" :y="Y(last.p99)">2.1 s</text>
    <g v-for="s in [1, 2]" :key="s">
      <path class="grid" :d="`M46,${Y(s * 1000)} H590`" />
      <text class="tick" x="22" :y="Y(s * 1000)">{{ s }} s</text>
    </g>
    <text class="tick" x="46" y="8" style="text-anchor: start">time until the answer</text>
    <text v-if="step > 0" class="cap hot" :x="X(5) - 32" y="195" style="text-anchor: end">the slowest 1%</text>
    <text class="cap" :x="X(6) + 14" :y="Y(last.p50) + 28" style="font-size: 22px">median</text>
    <text class="tick" x="318" y="464">strangers at the same time</text>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
  overflow: visible;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
  dominant-baseline: central;
}
.tick {
  fill: var(--muted);
  text-anchor: middle;
}
.lab {
  font-size: 28px;
  font-weight: 700;
}
.cap {
  font-size: 24px;
}
.axis {
  stroke: var(--outline);
  stroke-width: 2px;
}
.grid {
  stroke: var(--outline);
  stroke-width: 1px;
  stroke-dasharray: 4 6;
}
.line {
  fill: none !important;
  stroke-width: 4px;
}
.p50 {
  fill: var(--ink);
  stroke: var(--ink);
}
.p99 {
  fill: var(--accent);
  stroke: var(--accent);
}
.hot {
  fill: var(--accent);
}
</style>
