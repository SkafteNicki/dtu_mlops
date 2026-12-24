<!-- The Netflix Prize, one square per model: 2 of the 107 from 2007 went online, none of the hundreds that won in 2009. -->
<script setup lang="ts">
const grid = (n: number, cols: number, step: number) =>
  Array.from({ length: n }, (_, i) => ({ x: (i % cols) * step, y: Math.floor(i / cols) * step }))
const A = grid(107, 12, 25)
const B = grid(300, 25, 20.4)
</script>

<template>
  <svg viewBox="0 0 877 334" role="img" aria-label="2007: 2 of 107 algorithms went into production. 2009: none of the hundreds of models in the winning solution did.">
    <text class="h" x="0" y="14">2007, first yearly prize</text>
    <g transform="translate(0 36)"><rect v-for="(p, i) in A" :key="i" :class="{ on: i < 2 }" :x="p.x" :y="p.y" width="20" height="20" rx="2" /></g>
    <text class="big on" x="0" y="296">2</text>
    <text class="cap" x="36" y="298">of 107 went online</text>
    <text class="h" x="367" y="14">2009, the winner of the million</text>
    <g transform="translate(367 36)"><rect v-for="(p, i) in B" :key="i" :x="p.x" :y="p.y" width="15.6" height="15.6" rx="2" /></g>
    <text class="big on" x="367" y="296">0</text>
    <text class="cap" x="407" y="298">of “hundreds” went online</text>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
rect {
  fill: var(--outline);
}
rect.on {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.h {
  font-size: 22px;
  font-weight: 600;
}
.big {
  fill: var(--accent);
  font-size: 54px;
  font-weight: 700;
}
.cap {
  font-size: 24px;
}
</style>
