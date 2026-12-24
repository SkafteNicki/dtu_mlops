<!-- A sketch, not data: every layer of abstraction lowers the barrier to entry and lets more people in. -->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 3 })
// [x, y on the curve, label, people]
const STOPS: [number, number, string, number][] = [
  [110, 292, 'The math itself', 1],
  [325, 256, 'A framework', 5],
  [545, 172, 'A high-level framework', 18],
  [765, 52, 'A coding agent', 48],
]
const person = (i: number, n: number, x: number) => {
  const per = Math.min(8, Math.ceil(Math.sqrt(n * 1.4)))
  const inRow = Math.min(per, n - Math.floor(i / per) * per)
  return `translate(${x + ((i % per) - (inRow - 1) / 2) * 21} ${318 - Math.floor(i / per) * 33})`
}
</script>

<template>
  <svg class="barrier" viewBox="0 0 877 372" role="img" aria-label="Sketch: people who can join rises as the barrier to entry drops, from math to framework to high-level framework to coding agent">
    <path class="curve" d="M40,298 C250,290 420,250 560,164 S760,60 862,8" />
    <path class="axis" d="M24,10 V336 H866" />
    <text class="ax" transform="translate(9 176) rotate(-90)">people who can join</text>
    <text class="ax" x="445" y="358">barrier to entry gets lower →</text>
    <g v-for="([x, y, label, n], i) in STOPS" :key="label" class="stop" :class="{ off: i > step, hot: i === step }">
      <g v-for="p in n" :key="p" :transform="person(p - 1, n, x)" class="person"><circle r="5" cy="-9" /><path d="M-7,12 q0,-14 7,-14 q7,0 7,14 z" /></g>
      <circle class="dot" :cx="x" :cy="y" r="9" />
      <text class="label" :x="i > 1 ? x - 20 : x" :y="i > 1 ? y - 14 : y - 30" :class="{ end: i > 1 }">{{ label }}</text>
    </g>
  </svg>
</template>

<style scoped>
.barrier {
  display: block;
  width: 100%;
}
.axis,
.curve {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2.5px;
}
.curve {
  stroke: var(--outline);
  stroke-width: 4px;
}
.stop {
  transition: opacity 0.3s;
}
.off {
  opacity: 0;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
  text-anchor: middle;
  dominant-baseline: central;
}
.ax {
  fill: var(--muted);
  font-size: 19px;
}
.label {
  font-weight: 600;
}
.end {
  text-anchor: end;
}
.dot {
  fill: var(--robot-metal);
  stroke: var(--paper);
  stroke-width: 3px;
}
.hot .dot {
  fill: var(--accent);
}
.hot .label {
  fill: var(--accent);
}
.person {
  fill: var(--robot-metal);
}
.hot .person {
  fill: var(--accent);
}
</style>
