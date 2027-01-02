<!-- src: DTU grade statistics, "Winter 2021" to "Winter 2025", registered. DTU's Winter 2025 is January 2026. -->
<script setup lang="ts">
import { logistics } from '../logistics'

const now = logistics.students
const BARS = [
  [2022, 102],
  [2023, 195],
  [2024, 277],
  [2025, 376],
  [2026, 445],
] as [number, number][]
const top = Math.max(500, now)
const h = (n: number) => (n / top) * 270
</script>

<template>
  <svg class="students" viewBox="0 0 560 340" role="img" aria-label="Registered students: 102, 195, 277, 376 and 445 in January 2022 to 2026">
    <g v-for="([year, n], i) in BARS" :key="year">
      <rect :x="i * 94 + 6" :y="300 - h(n)" width="72" :height="h(n)" />
      <text class="n" :x="i * 94 + 42" :y="286 - h(n)">{{ n }}</text>
      <text class="year" :x="i * 94 + 42" y="324">{{ year }}</text>
    </g>
    <rect class="you" :class="{ filled: now }" x="476" :y="300 - h(now || 500)" width="72" :height="h(now || 500)" />
    <text class="n hot" x="512" :y="now ? 286 - h(now) : 165">{{ now || 'you' }}</text>
    <text class="year" x="512" y="324">2027</text>
    <path d="M0,300 H556" />
  </svg>
</template>

<style scoped>
.students {
  display: block;
  width: 100%;
  overflow: visible;
}
rect {
  fill: var(--outline);
}
.you {
  fill: none;
  stroke: var(--accent);
  stroke-width: 3px;
  stroke-dasharray: 8 6;
}
.you.filled {
  fill: var(--accent);
  stroke: none;
}
path {
  stroke: var(--ink);
  stroke-width: 2px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
}
.n {
  font-size: 25px;
  font-weight: 600;
}
.hot {
  fill: var(--accent);
  font-size: 30px;
}
.year {
  fill: var(--muted);
  font-size: 20px;
}
</style>
