<!-- Positions read off the chart in Full Stack Deep Learning, spring 2021, lecture 13. Bubble: communication and writing. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const X = (v: number) => 66 + v * 500
const Y = (v: number) => 352 - v * 340
const R = [
  { n: 'Data scientist', x: 0.52, y: 0.32, r: 21, at: 1 },
  { n: 'ML researcher', x: 0.92, y: 0.38, r: 15, at: 1 },
  { n: 'ML engineer', x: 0.65, y: 0.72, r: 9, at: 1 },
  { n: 'ML product manager', x: 0.35, y: 0.1, r: 27, at: 1 },
  { n: 'MLOps engineer', x: 0.13, y: 0.93, r: 9, at: 2 },
]
</script>

<template>
  <svg class="roles" viewBox="0 0 600 396" role="img" aria-label="Roles by machine learning skill and software engineering skill">
    <path class="axis" d="M66,8 V352 H590" />
    <text class="ax" x="328" y="382">machine learning →</text>
    <text class="ax" transform="translate(38 180) rotate(-90)">software engineering →</text>
    <g v-if="step < 1" class="ask"><text x="328" y="180">?</text></g>
    <g v-for="r in R" :key="r.n" :class="{ hot: r.at === 2, gone: step < r.at }">
      <circle :cx="X(r.x)" :cy="Y(r.y)" :r="r.r" />
      <text :x="r.x > 0.8 ? X(r.x) + 40 : X(r.x) + r.r + 9" :y="r.x > 0.8 ? Y(r.y) - 32 : Y(r.y)" :class="{ end: r.x > 0.8 }">{{ r.n }}</text>
    </g>
  </svg>
</template>

<style scoped>
.roles {
  display: block;
  width: 100%;
}
.axis {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  font-weight: 600;
  dominant-baseline: central;
}
.ax {
  fill: var(--muted);
  text-anchor: middle;
}
.end {
  text-anchor: end;
}
.ask text {
  fill: var(--line);
  font-size: 190px;
  text-anchor: middle;
}
circle {
  fill: var(--outline);
}
.hot circle {
  fill: var(--accent);
}
.hot text {
  fill: var(--accent);
  font-size: 26px;
  font-weight: 700;
}
g {
  transition: opacity 0.3s;
}
.gone {
  opacity: 0;
}
</style>
