<!-- Microsoft's MLOps maturity model as stairs, with the days of the course on them. -->
<script setup lang="ts">
const STEPS = [
  { n: 'No MLOps', d: ['A model on', 'somebody’s laptop'] },
  { n: 'DevOps', d: ['Code is versioned,', 'tests are automatic'], hot: true },
  { n: 'Automated training', d: ['Every run can', 'be repeated'] },
  { n: 'Automated deployment', d: ['Good models ship', 'by themselves'] },
  { n: 'Full MLOps', d: ['Drift starts', 'a new training'] },
]
const x = (i: number) => i * 176
const y = (i: number) => 292 - i * 50
</script>

<template>
  <svg class="ladder" viewBox="0 0 877 400" role="img" aria-label="Five stairs. Level 0: no MLOps. Level 1: DevOps, where today's lecture belongs. Level 2: automated training. Level 3: automated deployment. Level 4: full MLOps.">
    <g v-for="(s, i) in STEPS" :key="i" :class="{ hot: s.hot }">
      <rect class="step" :x="x(i) + 2" :y="y(i)" width="172" :height="396 - y(i)" />
      <text class="lvl" :x="x(i) + 14" :y="y(i) + 24">{{ i }}</text>
      <text v-if="i !== 3 && i !== 2" class="n" :x="x(i) + 36" :y="y(i) + 24">{{ s.n }}</text>
      <template v-else><text class="n" :x="x(i) + 36" :y="y(i) + 24">Automated</text><text class="n" :x="x(i) + 14" :y="y(i) + 47">{{ s.n.split(' ')[1] }}</text></template>
      <text v-for="(d, k) in s.d" :key="k" class="d" :x="x(i) + 14" :y="y(i) + (i === 2 || i === 3 ? 73 : 53) + k * 21">{{ d }}</text>
    </g>
    <g transform="translate(212 66) scale(0.72)"><Robot bare mood="happy" arms="up" /></g>
    <text class="you" x="284" y="40">you, tonight</text>
    <slot />
  </svg>
</template>

<style scoped>
.ladder {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.step {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.lvl {
  fill: var(--accent);
  font-size: 27px;
  font-weight: 700;
}
.n {
  font-size: 19px;
  font-weight: 700;
}
.d {
  fill: var(--muted);
  font-size: 18px;
}
.hot .step {
  fill: var(--accent);
  stroke: var(--accent);
}
.hot text {
  fill: var(--on-accent);
}
.you {
  font-size: 21px;
  font-weight: 700;
  text-anchor: middle;
}
</style>
