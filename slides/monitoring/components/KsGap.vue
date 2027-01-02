<!--
  Two empirical distribution functions of brightness, and the biggest gap between them: the KS statistic.
  step 0: 150 new images of the same kind. step 1: 150 photos of real hands. The curves are drawn from 61 quantiles.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { bright } from './data'

const props = defineProps<{ step: number }>()

const x = (v: number) => 54 + ((v - 0.2) / 0.8) * 500
const y = (p: number) => 316 - p * 290
const set = computed(() => (props.step > 0 ? { q: bright.photos, ks: '1.00', name: 'real photos', at: 0.645 } : { q: bright.control, ks: '0.10', name: 'new images', at: 0 }))
const cdf = (q: number[], v: number) => {
  if (v <= q[0]) return 0
  if (v >= q[q.length - 1]) return 1
  const i = q.findIndex((a) => a > v)
  return (i - 1 + (v - q[i - 1]) / (q[i] - q[i - 1] || 1)) / (q.length - 1)
}
const path = (q: number[]) => {
  const xs = Array.from({ length: 321 }, (_, i) => 0.2 + i * 0.0025)
  return xs.map((v, i) => `${i ? 'L' : 'M'}${x(v).toFixed(1)},${y(cdf(q, v)).toFixed(1)}`).join('')
}
const gap = computed(() => {
  const xs = Array.from({ length: 321 }, (_, i) => 0.2 + i * 0.0025)
  const d = (v: number) => Math.abs(cdf(bright.reference, v) - cdf(set.value.q, v))
  const v = set.value.at || xs.reduce((a, b) => (d(b) > d(a) ? b : a))
  return { v, a: cdf(bright.reference, v), b: cdf(set.value.q, v) }
})
</script>

<template>
  <svg class="ks" viewBox="0 0 580 366" role="img" :aria-label="`Two cumulative curves of brightness. The biggest gap between training images and ${set.name} is ${set.ks}.`">
    <line v-for="p in [0, 0.5, 1]" :key="p" class="grid" x1="54" x2="554" :y1="y(p)" :y2="y(p)" />
    <text v-for="p in [0, 0.5, 1]" :key="`t${p}`" class="tick end" x="46" :y="y(p)">{{ p * 100 }}%</text>
    <text class="tick" :x="x(0.25)" y="336">0.25</text>
    <text class="tick" :x="x(0.5)" y="336">0.5</text>
    <text class="tick" :x="x(0.75)" y="336">0.75</text>
    <text class="tick" :x="x(1)" y="336">1</text>
    <text class="tick" x="304" y="357">brightness</text>
    <path class="ref" :d="path(bright.reference)" />
    <path class="win" :d="path(set.q)" />
    <line class="gap" :x1="x(gap.v)" :x2="x(gap.v)" :y1="y(gap.a)" :y2="y(gap.b)" />
    <template v-if="step > 0">
      <text class="big" :x="x(gap.v) - 12" :y="y(0.5)">{{ set.ks }}</text>
      <text class="lab red end" :x="x(0.345)" :y="y(0.75)">real photos</text>
      <text class="lab" :x="x(0.865)" :y="y(0.28)">training</text>
      <text class="lab" :x="x(0.865)" :y="y(0.2)">images</text>
    </template>
    <template v-else>
      <text class="big" :x="x(gap.v) - 26" :y="y((gap.a + gap.b) / 2)">{{ set.ks }}</text>
      <text class="lab" :x="x(0.24)" :y="y(0.9)">training images</text>
      <text class="lab red" :x="x(0.24)" :y="y(0.8)">150 new images, same kind</text>
    </template>
  </svg>
</template>

<style scoped>
.ks {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.grid {
  stroke: var(--line);
  stroke-width: 1.5px;
}
.tick {
  fill: var(--muted);
  font-size: 17px;
  text-anchor: middle;
}
.end,
.tick.end {
  text-anchor: end;
}
.ref,
.win {
  fill: none;
  stroke-width: 4px;
  stroke-linejoin: round;
}
.ref {
  stroke: var(--ink);
}
.win {
  stroke: var(--accent);
}
.gap {
  stroke: var(--accent);
  stroke-width: 7px;
}
.big {
  fill: var(--accent);
  font-size: 46px;
  font-weight: 700;
  text-anchor: end;
}
.lab {
  font-size: 20px;
  font-weight: 600;
}
.red {
  fill: var(--accent);
}
</style>
