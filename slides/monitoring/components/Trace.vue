<!--
  Seventy seconds of our API, measured. At second 43 the traffic changes from training-like images to real photos.
  step 0: the three graphs everybody has. step 1: accuracy, which only we know, because we know the labels.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { trace } from './data'

const props = defineProps<{ step: number }>()

const X0 = 210
const X1 = 866
const x = (t: number) => X0 + ((t - 5) / 64) * (X1 - X0)
const ROWS = [
  { key: 'rate', name: 'requests', unit: 'per second', max: 40 },
  { key: 'p95', name: 'slowest 5%', unit: 'milliseconds', max: 100 },
  { key: 'err', name: 'failing requests', unit: '%', max: 20 },
  { key: 'acc', name: 'accuracy', unit: '%', max: 100 },
] as const
const H = 56
const top = (i: number) => 38 + i * 76
const y = (i: number, v: number) => top(i) + H - (v / ROWS[i].max) * H
const path = (i: number) => trace[ROWS[i].key].map((v: number, j: number) => `${j ? 'L' : 'M'}${x(trace.t[j]).toFixed(1)},${y(i, v).toFixed(1)}`).join('')
const LETTERS = [
  { name: 'A', t: 14 },
  { name: 'B', t: 29 },
  { name: 'C', t: trace.cut },
  { name: 'D', t: 60 },
]
const shown = computed(() => props.step > 0)
</script>

<template>
  <svg class="trace" viewBox="0 0 876 352" role="img" aria-label="Requests per second, latency and failing requests over 70 seconds. All three look the same all the way. Accuracy falls from 93 to 36 percent at second 43, at letter C.">
    <g v-for="(r, i) in ROWS" :key="r.key" :class="{ hidden: r.key === 'acc' && !shown, acc: r.key === 'acc' }">
      <rect class="panel" :x="X0" :y="top(i)" :width="X1 - X0" :height="H" />
      <text class="name" x="0" :y="top(i) + 17">{{ r.name }}</text>
      <text class="unit" x="0" :y="top(i) + 41">{{ r.unit }}</text>
      <text class="scale" :x="X0 - 9" :y="top(i) + 8">{{ r.max }}</text>
      <text class="scale" :x="X0 - 9" :y="top(i) + H - 6">0</text>
      <path class="series" :d="path(i)" />
    </g>
    <g v-for="l in LETTERS" :key="l.name" :class="{ hit: shown && l.name === 'C', miss: shown && l.name !== 'C' }">
      <line :x1="x(l.t)" y1="30" :x2="x(l.t)" :y2="shown ? 322 : 246" />
      <circle :cx="x(l.t)" cy="16" r="15" />
      <text class="letter" :x="x(l.t)" y="17">{{ l.name }}</text>
    </g>
    <g v-if="shown">
      <text class="num" :x="x(23)" :y="top(3) + 36">93%</text>
      <text class="num red" :x="x(58)" :y="top(3) + 15">36%</text>
    </g>
    <text class="axis" :x="X0" y="342">0 s</text>
    <text class="axis end" :x="X1" y="342">70 s</text>
  </svg>
</template>

<style scoped>
.trace {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.panel {
  fill: var(--surface);
}
.name {
  font-size: 22px;
  font-weight: 600;
}
.unit,
.scale,
.axis {
  fill: var(--muted);
  font-size: 17px;
}
.scale,
.end {
  text-anchor: end;
}
.scale {
  font-size: 15px;
}
.series {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2.5px;
  stroke-linejoin: round;
}
.acc .series {
  stroke: var(--accent);
  stroke-width: 4px;
}
.hidden {
  visibility: hidden;
}
line {
  stroke: var(--outline);
  stroke-width: 1.5px;
  stroke-dasharray: 5 5;
}
circle {
  fill: var(--outline);
}
.letter {
  fill: var(--paper);
  font-size: 19px;
  font-weight: 700;
  text-anchor: middle;
}
.hit line {
  stroke: var(--accent);
  stroke-width: 3px;
  stroke-dasharray: none;
}
.hit circle {
  fill: var(--accent);
}
.hit .letter {
  fill: var(--on-accent);
}
.miss {
  opacity: 0.4;
}
.num {
  font-size: 32px;
  font-weight: 700;
  text-anchor: middle;
}
.red {
  fill: var(--accent);
}
</style>
