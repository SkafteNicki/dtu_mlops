<!-- "From that to this...": a curved surface with a shortest path, then Sculley's boxes. Both are own drawings. -->
<script setup lang="ts">
const project = (u: number, v: number) => {
  const z = 46 * Math.sin(u * 2.6 + 0.4) * Math.cos(v * 2.2 - 0.5)
  return [205 + (u - v) * 100, 88 + (u + v) * 36 - z]
}
const line = (f: (t: number) => number[]) =>
  Array.from({ length: 41 }, (_, i) => f(-1 + i / 20))
    .map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`)
    .join('')
const ticks = Array.from({ length: 13 }, (_, i) => -1 + i / 6)
const grid = [...ticks.map((v) => line((t) => project(t, v))), ...ticks.map((u) => line((t) => project(u, t)))]
const path = line((t) => project(0.8 * t, 0.62 * Math.sin(t * 1.9)))
const dots = [-1, 1].map((t) => project(0.8 * t, 0.62 * Math.sin(t * 1.9)))
// x, y, width, height, from Sculley et al. 2015, Fig. 1
const BOXES = [
  [0, 22, 66, 100],
  [70, 22, 66, 56],
  [70, 82, 100, 46],
  [140, 10, 62, 56],
  [206, 10, 74, 56],
  [206, 70, 74, 26],
  [174, 100, 106, 28],
  [284, 0, 62, 128],
  [350, 16, 60, 70],
]
</script>

<template>
  <svg class="fttt" viewBox="0 0 410 345" role="img" aria-label="A curved mathematical surface, and below it the boxes of a machine learning system">
    <path v-for="(d, i) in grid" :key="i" class="mesh" :d="d" />
    <path class="geo" :d="path" />
    <circle v-for="([x, y], i) in dots" :key="i" class="dot" :cx="x" :cy="y" r="6" />
    <text x="0" y="194">From that to this…</text>
    <g transform="translate(0 212)">
      <rect v-for="([x, y, w, h], i) in BOXES" :key="i" :x="x" :y="y" :width="w" :height="h" />
      <rect class="ml" x="176" y="72" width="24" height="22" />
    </g>
  </svg>
</template>

<style scoped>
.fttt {
  display: block;
  width: 100%;
  overflow: visible;
}
.mesh {
  fill: none;
  stroke: var(--outline);
  stroke-width: 1.4px;
}
.geo {
  fill: none;
  stroke: var(--accent);
  stroke-width: 5px;
  stroke-linecap: round;
}
.dot {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 25px;
  font-weight: 600;
}
rect {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.ml {
  fill: var(--accent);
  stroke: var(--accent);
}
</style>
