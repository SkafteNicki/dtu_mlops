<!-- Two ways to share the work over the six project days. The columns are the days. -->
<script setup lang="ts">
const L = 196
const w = (877 - L) / 6
const x = (d: number) => L + d * w
const LANES = ['Data', 'Model', 'Docker', 'Tests and CI', 'API']
const THEN = [
  ['all the photos', 'photos from real kitchens'],
  ['log every run', 'retrain'],
  ['one image for everybody', 'builds itself'],
  ['tests on every pull request', 'no bad model gets out'],
  ['answers on a laptop', 'online, and somebody watches it'],
]
// [start, end] of the real work in days, and what the person does until then
const QUEUE: [number, number, string][] = [
  [0, 1.7, ''],
  [1.7, 3, 'waits for the data'],
  [3, 4, 'waits for the model, draws a logo'],
  [4, 5, 'gives feedback on the logo'],
  [5, 6, 'has a very nice logo'],
]
</script>

<template>
  <svg viewBox="0 0 877 392" role="img" aria-label="Plan A: five people work one after the other and wait most of the time. Plan B: the group first makes one bad run together, then works in parallel.">
    <text v-for="(d, i) in ['8 Jan', '14', '15', '20', '21', '22 Jan']" :key="d" class="date" :x="x(i + 0.5)" y="12">{{ d }}</text>
    <text class="plan" x="0" y="12">Plan A: a queue</text>
    <g v-for="(q, i) in QUEUE" :key="i" :transform="`translate(0 ${30 + i * 30})`">
      <text class="lane" x="0" y="13">{{ LANES[i] }}</text>
      <rect class="wait" :x="L" y="0" :width="6 * w" height="26" />
      <text v-if="q[2]" class="why" :x="L + 10" y="13">{{ q[2] }}</text>
      <rect class="work" :x="x(q[0])" y="0" :width="(q[1] - q[0]) * w" height="26" />
    </g>
    <text class="plan hot" x="0" y="212">Plan B: one bad run first, then everybody at once</text>
    <g v-for="(l, i) in LANES" :key="l" :transform="`translate(0 ${234 + i * 30})`">
      <text class="lane" x="0" y="13">{{ l }}</text>
      <rect class="work" :x="x(1)" y="0" height="26" :width="5 * w" />
      <text class="then" :x="x(1) + 10" y="13">{{ THEN[i][0] }}</text>
      <text class="then" :x="x(3) + 12" y="13">{{ THEN[i][1] }}</text>
    </g>
    <rect class="first" :x="x(0)" y="234" :width="w - 5" height="146" rx="4" />
    <text class="run" :x="x(0.5) - 2" y="290">one bad</text>
    <text class="run" :x="x(0.5) - 2" y="316">run</text>
    <path class="swap" :d="`M${x(3)},226 V388`" />
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 18px;
  dominant-baseline: central;
}
.date {
  fill: var(--muted);
  text-anchor: middle;
}
.plan {
  font-size: 21px;
  font-weight: 700;
}
.wait {
  fill: var(--surface);
}
.why {
  fill: var(--muted);
  font-size: 17px;
  font-style: italic;
}
.work {
  fill: var(--outline);
}
.then {
  font-size: 17px;
}
.first {
  fill: var(--accent);
}
.run {
  fill: var(--on-accent);
  font-size: 23px;
  font-weight: 700;
  text-anchor: middle;
}
.swap {
  stroke: var(--paper);
  stroke-width: 6px;
}
</style>
