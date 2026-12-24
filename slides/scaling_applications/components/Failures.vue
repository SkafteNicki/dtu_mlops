<!-- 419 unexpected stops in 54 days, drawn evenly, day by day. -->
<script setup lang="ts">
const N = 419
const COLS = 54
const dots = Array.from({ length: N }, (_, i) => ({ x: (i % COLS) * 16.2 + 8, y: Math.floor(i / COLS) * 19 + 10 }))
</script>

<template>
  <svg class="fail" viewBox="0 0 877 184" role="img" aria-label="419 crosses, one for every unexpected stop in 54 days">
    <path v-for="(d, i) in dots" :key="i" :d="`M${d.x - 4.5},${d.y - 4.5} l9,9 m0,-9 l-9,9`" />
    <text x="0" y="172">day 1</text><text class="end" x="874" y="172">day 54</text>
  </svg>
</template>

<style scoped>
.fail {
  display: block;
  width: 100%;
}
path {
  fill: none;
  stroke: var(--accent);
  stroke-width: 3px;
  stroke-linecap: round;
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 20px;
  dominant-baseline: central;
}
.end {
  text-anchor: end;
}
</style>
