<!--
  Accuracy on 150 held-out real photos after retraining, five seeds per point, our run of the course recipe.
  Line: every batch gets the same share of the training. Hollow: the same 24 photos, all images shuffled together.
-->
<script setup lang="ts">
const EQUAL: { k: number; v: number[] }[] = [
  { k: 0, v: [0.313, 0.367, 0.333, 0.313, 0.213] },
  { k: 1, v: [0.713, 0.36, 0.52, 0.633, 0.453] },
  { k: 3, v: [0.76, 0.76, 0.627, 0.833, 0.9] },
  { k: 5, v: [0.773, 0.88, 0.853, 0.847, 0.913] },
  { k: 8, v: [0.913, 0.873, 0.82, 0.84, 0.753] },
]
const UNIFORM = [0.333, 0.333, 0.367, 0.4, 0.3]
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
const x = (k: number) => 76 + k * 55
const y = (p: number) => 316 - p * 296
const line = EQUAL.map((e, i) => `${i ? 'L' : 'M'}${x(e.k)},${y(mean(e.v)).toFixed(1)}`).join('')
const pct = (v: number[]) => `${Math.round(mean(v) * 100)}%`
</script>

<template>
  <svg class="retrain" viewBox="0 0 600 372" role="img" :aria-label="`Accuracy on real hands grows from ${pct(EQUAL[0].v)} without photos to ${pct(EQUAL[4].v)} with eight photos per class when every batch gets an equal share, and stays at ${pct(UNIFORM)} when the photos are simply added.`">
    <g v-for="p in [0, 0.5, 1]" :key="p">
      <line class="grid" x1="60" x2="540" :y1="y(p)" :y2="y(p)" />
      <text class="tick end" x="52" :y="y(p)">{{ p * 100 }}%</text>
    </g>
    <path class="mean" :d="line" />
    <g v-for="e in EQUAL" :key="e.k">
      <circle v-for="(v, i) in e.v" :key="i" class="seed" :cx="x(e.k)" :cy="y(v)" r="5" />
      <text class="tick" :x="x(e.k)" y="336">{{ e.k }}</text>
    </g>
    <circle v-for="(v, i) in UNIFORM" :key="i" class="uni" :cx="x(8)" :cy="y(v)" r="5" />
    <text class="value red" :x="x(8) + 14" :y="y(mean(EQUAL[4].v))">{{ pct(EQUAL[4].v) }}</text>
    <text class="value" :x="x(8) + 14" :y="y(mean(UNIFORM))">{{ pct(UNIFORM) }}</text>
    <text class="lab red" :x="x(3.4)" :y="y(0.6)">same share per batch</text>
    <text class="lab end" :x="x(8) - 14" :y="y(0.27)">just added</text>
    <text class="tick" x="300" y="360">labelled photos per class</text>
  </svg>
</template>

<style scoped>
.retrain {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.grid {
  stroke: var(--line);
  stroke-width: 1.5px;
}
.tick {
  fill: var(--muted);
  font-size: 19px;
  text-anchor: middle;
}
.end,
.tick.end {
  text-anchor: end;
}
.mean {
  fill: none;
  stroke: var(--accent);
  stroke-width: 5px;
  stroke-linejoin: round;
}
.seed {
  fill: var(--accent);
  opacity: 0.55;
}
.uni {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2.5px;
}
.value {
  font-size: 34px;
  font-weight: 700;
}
.lab {
  font-size: 20px;
  font-weight: 600;
}
.red {
  fill: var(--accent);
}
</style>
