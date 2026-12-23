<!-- Loss per epoch of the course model, trained on all of labels.csv and on its first 1,500 rows. Measured, seed 2. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
const RUNS = [
  { name: 'Run A', test: '96%', loss: [1.1, 1.08, 1.01, 0.9, 0.77, 0.66, 0.62, 0.59, 0.55, 0.47], verdict: 'all 2,370 rows', bad: false },
  { name: 'Run B', test: '97%', loss: [0.77, 0.7, 0.69, 0.65, 0.61, 0.54, 0.53, 0.37, 0.34, 0.32], verdict: 'cut after row 1,500', bad: true },
]
const x = (i: number) => 52 + i * 38
const y = (v: number) => 238 - v * 190
const line = (l: number[]) => l.map((v, i) => `${i ? 'L' : 'M'}${x(i)},${y(v)}`).join(' ')
</script>

<template>
  <div class="runs">
    <div v-for="r in RUNS" :key="r.name" class="run" :class="{ bad: r.bad && shown }">
      <div class="head"><b>{{ r.name }}</b><span v-if="shown">{{ r.verdict }}</span></div>
      <svg viewBox="0 0 420 280" role="img" :aria-label="`${r.name}: the training loss falls from ${r.loss[0]} to ${r.loss[9]} in 10 epochs`">
        <path class="axis" d="M52,20 V238 H408" />
        <text v-for="v in [0, 0.5, 1]" :key="v" class="tick" x="42" :y="y(v)">{{ v }}</text>
        <path class="loss" :d="line(r.loss)" />
        <circle :cx="x(9)" :cy="y(r.loss[9])" r="6" />
        <text class="val" :x="x(9) - 4" :y="y(r.loss[9]) - 24">{{ r.loss[9] }}</text>
        <text class="lab" x="230" y="262">10 epochs, training loss</text>
      </svg>
      <div class="foot">accuracy on its own test split: <b>{{ r.test }}</b></div>
    </div>
  </div>
</template>

<style scoped>
.runs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.4rem;
}
.run {
  padding: 0.5rem 0.9rem 0.6rem;
  border: 2px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.bad {
  border-color: var(--accent);
}
.head {
  display: flex;
  gap: 0.9rem;
  align-items: baseline;
  font-size: 1.15rem;
}
.head b {
  font-size: 1.35rem;
}
.bad .head span {
  color: var(--accent);
  font-weight: 700;
}
svg {
  display: block;
  width: 100%;
  max-height: 15.2rem;
}
.axis {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
}
.loss {
  fill: none;
  stroke: var(--ink);
  stroke-width: 4px;
  stroke-linejoin: round;
}
circle {
  fill: var(--ink);
}
.bad .loss {
  stroke: var(--accent);
}
.bad circle {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.tick {
  fill: var(--muted);
  font-size: 19px;
  text-anchor: end;
}
.lab {
  fill: var(--muted);
  font-size: 19px;
  text-anchor: middle;
}
.val {
  font-size: 23px;
  font-weight: 700;
  text-anchor: middle;
}
.foot {
  font-size: 1.15rem;
}
</style>
