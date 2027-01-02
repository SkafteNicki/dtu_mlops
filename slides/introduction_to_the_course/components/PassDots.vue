<!-- One dot per student who took the exam, January 2022 to January 2026: 1,313 passed, 8 did not. -->
<script setup lang="ts">
const COLS = 40
const FAILED = new Set([87, 252, 398, 561, 733, 905, 1078, 1246])
const dots = Array.from({ length: 1321 }, (_, i) => ({ x: 5 + (i % COLS) * 10, y: 5 + Math.floor(i / COLS) * 7.6, bad: FAILED.has(i) }))
</script>

<template>
  <svg class="dots" viewBox="0 0 400 260" role="img" aria-label="1,321 dots, 8 of them red">
    <circle v-for="(d, i) in dots" :key="i" :class="{ bad: d.bad }" :cx="d.x" :cy="d.y" :r="d.bad ? 6 : 2.4" />
  </svg>
</template>

<style scoped>
.dots {
  display: block;
  width: 100%;
}
circle {
  fill: var(--muted);
}
.bad {
  fill: var(--accent);
}
</style>
