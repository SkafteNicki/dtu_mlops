<!--
  Test accuracy of the Day 1 solution, run 21 times without changing anything.
    <SeedDots />            all runs, unseeded
    <SeedDots seeded />     the same axis, plus the runs with a fixed seed
-->
<script setup lang="ts">
// src: our own runs, 24 December 2026: correct predictions out of 372 test images, PyTorch 2.7.1, GTX 1060
const RUNS = [246, 292, 296, 312, 317, 322, 323, 324, 331, 332, 332, 336, 336, 341, 342, 344, 346, 347, 348, 354, 355]
const props = defineProps<{ seeded?: boolean }>()
const x = (v: number) => 30 + ((v - 62) / (100 - 62)) * 817
const acc = RUNS.map((r) => (100 * r) / 372).sort((a, b) => a - b)
// stack dots that would overlap
const R = props.seeded ? 11 : 14
const dots: { x: number; k: number }[] = []
for (const a of acc) {
  let k = 0
  while (dots.some((d) => d.k === k && Math.abs(d.x - x(a)) < 2 * R + 1)) k++
  dots.push({ x: x(a), k })
}
const base = props.seeded ? 112 : 222
const lo = acc[0]
const hi = acc[acc.length - 1]
</script>

<template>
  <svg class="dots" :viewBox="seeded ? '0 0 877 262' : '0 0 877 292'" role="img" :aria-label="`${acc.length} runs of the same script give between ${lo.toFixed(0)} and ${hi.toFixed(0)} percent test accuracy`">
    <g v-if="!seeded">
      <text class="end hot" :x="x(lo)" y="120">{{ lo.toFixed(0) }}%</text>
      <text class="end hot" :x="x(hi) + 12" y="52">{{ hi.toFixed(0) }}%</text>
      <path class="lead" :d="`M${x(lo)},150 V${base - 34} M${x(hi)},80 V${base - 72}`" />
      <text class="gap" :x="x(74)" y="52">You run it once. Which dot is in your report?</text>
    </g>
    <text v-else class="row" x="0" y="16">no seed</text>
    <circle v-for="(d, i) in dots" :key="i" :cx="d.x" :cy="base - R - 3 - d.k * (2 * R + 2)" :r="R" />
    <path class="axis" :d="`M${x(62)},${base} H${x(100)}`" />
    <g v-if="seeded" v-click="1">
      <text class="row" x="0" y="146">torch.manual_seed(42)</text>
      <circle class="hit" :cx="x((100 * 337) / 372)" cy="176" :r="R + 1" />
      <path class="axis" :d="`M${x(62)},193 H${x(100)}`" />
      <text class="same" :x="x((100 * 337) / 372) - 22" y="176">run it as often as you like</text>
    </g>
    <g v-for="t in [65, 70, 75, 80, 85, 90, 95, 100]" :key="t">
      <text class="tick" :x="x(t)" :y="seeded ? 218 : base + 24">{{ t }}%</text>
    </g>
    <text class="tick" x="438" :y="seeded ? 248 : base + 56">accuracy on the same 372 test images</text>
  </svg>
</template>

<style scoped>
.dots { display: block; width: 100%; }
text { fill: var(--ink); font-family: var(--font-sans); dominant-baseline: central; }
circle { fill: var(--robot-metal); stroke: var(--paper); stroke-width: 1.5px; }
.hit { fill: var(--accent); }
.axis { stroke: var(--outline); stroke-width: 2px; }
.lead { stroke: var(--accent); stroke-width: 2px; stroke-dasharray: 4 4; }
.end { font-size: 46px; font-weight: 700; text-anchor: middle; }
.hot { fill: var(--accent); }
.tick { fill: var(--muted); font-size: 19px; text-anchor: middle; }
.row { font-family: var(--font-mono); font-size: 19px; font-weight: 700; }
.same { font-size: 19px; text-anchor: end; }
.gap { fill: var(--ink); font-size: 24px; text-anchor: middle; }
</style>
