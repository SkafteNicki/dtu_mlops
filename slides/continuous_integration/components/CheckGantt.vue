<!-- The 36 checks of one TorchMetrics pull request, when each one ran. -->
<script setup lang="ts">
// src: GitHub API, check runs of 9f3fbd70 (PR 3654), read 24 December 2026: [group, start, end] in seconds
const RUNS = [
  [0, 19, 504],
  [0, 19, 397],
  [0, 20, 371],
  [0, 19, 348],
  [0, 19, 201],
  [0, 18, 153],
  [0, 4, 125],
  [0, 3, 109],
  [0, 3, 92],
  [0, 3, 88],
  [0, 3, 85],
  [0, 3, 85],
  [0, 3, 76],
  [0, 3, 75],
  [0, 3, 64],
  [0, 3, 63],
  [0, 3, 63],
  [0, 3, 61],
  [1, 45, 254],
  [1, 44, 223],
  [1, 45, 216],
  [1, 44, 196],
  [1, 96, 211],
  [1, 91, 171],
  [1, 3, 25],
  [1, 28, 42],
  [1, 257, 261],
  [2, 0, 484],
  [2, 0, 393],
  [2, 0, 299],
  [2, 3, 20],
  [2, 484, 484],
  [3, 4, 144],
  [3, 4, 26],
  [3, 5, 16],
  [3, 506, 508],
]
const GROUPS = ['run the tests', 'build and install', 'build the docs', 'types and the rest']
const x = (s: number) => 178 + (s / 508) * 400
const y = (i: number) => 6 + i * 9.7 + RUNS[i][0] * 10
const mid = (g: number) => {
  const n = RUNS.map((r, i) => (r[0] === g ? y(i) : -1)).filter((v) => v >= 0)
  return (n[0] + n[n.length - 1]) / 2 + 3
}
</script>

<template>
  <svg class="gantt" viewBox="0 0 600 420" role="img" aria-label="36 bars, one for each check of one pull request. All are done after 8 minutes and 28 seconds.">
    <g v-for="m in [0, 2, 4, 6, 8]" :key="m">
      <path class="grid" :d="`M${x(m * 60)},2 V388`" />
      <text class="tick" :x="x(m * 60)" y="405">{{ m }} min</text>
    </g>
    <text v-for="(g, i) in GROUPS" :key="g" class="group" x="166" :y="mid(i)">{{ g }}</text>
    <rect v-for="(r, i) in RUNS" :key="i" :class="{ hot: r[0] === 0 }" :x="x(r[1])" :y="y(i)" :width="Math.max(4, x(r[2]) - x(r[1]))" height="7.4" rx="1.5" />
  </svg>
</template>

<style scoped>
.gantt {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.group {
  font-size: 19px;
  font-weight: 600;
  text-anchor: end;
}
.tick {
  fill: var(--muted);
  font-size: 18px;
  text-anchor: middle;
}
.grid {
  stroke: var(--line);
  stroke-width: 2px;
}
rect {
  fill: var(--outline);
}
rect.hot {
  fill: var(--accent);
}
</style>
