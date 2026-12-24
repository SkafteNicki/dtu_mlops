<!-- One 1000 x 1000 matrix product, measured. Bars are linear and to scale, which is the joke. -->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 2 })
const RUNS: [string, string, number][] = [
  ['Three Python loops', '104 s', 716],
  ['PyTorch on a laptop CPU', '0.01 s', 0.7],
  ['PyTorch on a 2016 gaming GPU', '0.0008 s', 0.4],
]
</script>

<template>
  <svg class="speed" viewBox="0 0 716 232" role="img" aria-label="Python loops 104 seconds, PyTorch on CPU 0.01 seconds, PyTorch on GPU 0.0008 seconds">
    <g v-for="([name, time, w], i) in RUNS" :key="name" :transform="`translate(0 ${i * 80})`" :class="{ off: i > step, hot: i === 2 }">
      <text x="0" y="14">{{ name }}</text>
      <text class="time" x="716" y="14">{{ time }}</text>
      <rect x="0" y="32" :width="w" height="32" />
    </g>
    <text class="note" :class="{ off: step < 2 }" x="12" y="209">← drawn to scale, this bar would be thinner than a hair</text>
  </svg>
</template>

<style scoped>
.speed {
  display: block;
  width: 100%;
}
g,
.note {
  transition: opacity 0.3s;
}
.off {
  opacity: 0;
}
rect {
  fill: var(--robot-metal);
}
.hot rect {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  dominant-baseline: central;
}
.time {
  font-size: 29px;
  font-weight: 700;
  text-anchor: end;
}
.hot .time {
  fill: var(--accent);
}
.note {
  fill: var(--muted);
  font-size: 19px;
}
</style>
