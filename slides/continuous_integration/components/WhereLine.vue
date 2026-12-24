<!-- The 21 honest runs of the reproducibility lecture, two broken models, and a pass mark. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
// src: our own runs, 24 December 2026, see the reproducibility deck: correct out of 372 test images
const RUNS = [246, 292, 296, 312, 317, 322, 323, 324, 331, 332, 332, 336, 336, 341, 342, 344, 346, 347, 348, 354, 355]
const x = (v: number) => 24 + ((v - 28) / (100 - 28)) * 830
const R = 10.5
const dots: { x: number; k: number }[] = []
for (const a of RUNS.map((r) => (100 * r) / 372)) {
  let k = 0
  while (dots.some((d) => d.k === k && Math.abs(d.x - x(a)) < 2 * R + 1)) k++
  dots.push({ x: x(a), k })
}
const base = 234
const BAD = [33.3, 40.6]
</script>

<template>
  <svg class="line" viewBox="0 0 877 300" role="img" aria-label="Test accuracy of 21 runs of healthy code, from 66 to 95 percent, and of two broken models near 35 percent. A pass mark at 90 percent stops 11 healthy runs. A pass mark at 60 percent stops none, and still stops both broken models.">
    <text class="lab" :x="x(73)" y="130">healthy code, 21 runs</text>
    <text class="lab hot" :x="x(30)" y="182">two of our bugs</text>
    <circle v-for="(d, i) in dots" :key="i" :cx="d.x" :cy="base - R - 3 - d.k * (2 * R + 2)" :r="R" />
    <circle v-for="b in BAD" :key="b" class="bad" :cx="x(b)" :cy="base - R - 3" :r="R" />
    <path class="axis" :d="`M${x(28)},${base} H${x(100)}`" />
    <text v-for="t in [30, 40, 50, 60, 70, 80, 90, 100]" :key="t" class="tick" :x="x(t)" :y="base + 22">{{ t }}%</text>
    <text class="tick" x="438" :y="base + 48">accuracy on the 372 test images</text>
    <g v-if="shown">
      <path class="mark" :d="`M${x(90)},44 V${base}`" />
      <text class="end b" :x="x(90) + 62" y="14">90%: 11 of 21 healthy runs fail</text>
      <path class="mark hot" :d="`M${x(60)},44 V${base}`" />
      <text class="b hot end" :x="x(60) + 26" y="14">60%: no healthy run fails</text>
    </g>
  </svg>
</template>

<style scoped>
.line {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  dominant-baseline: central;
}
circle {
  fill: var(--robot-metal);
  stroke: var(--paper);
  stroke-width: 1.5px;
}
.bad {
  fill: var(--accent);
}
.axis {
  stroke: var(--outline);
  stroke-width: 2px;
}
.lab {
  font-size: 21px;
}
.line .lab:first-of-type {
  text-anchor: middle;
}
.tick {
  fill: var(--muted);
  font-size: 18px;
  text-anchor: middle;
}
.mark {
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-dasharray: 7 6;
}
.mark.hot {
  stroke: var(--accent);
}
.b {
  font-size: 23px;
  font-weight: 700;
  }
.end {
  text-anchor: end;
}
text.hot {
  fill: var(--accent);
}
</style>
