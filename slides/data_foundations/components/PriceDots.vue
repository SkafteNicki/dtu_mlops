<!-- What the full spreadsheet cost: four counts at the same scale, one dot per 100 people. -->
<script setup lang="ts">
const GROUPS = [
  { n: 158, big: '15,841', text: ['cases reported', 'too late'], x: 0 },
  { n: 480, big: '48,000', text: ['contacts not', 'told in time'], x: 136 },
  { n: 1250, big: '125,000+', text: ['extra infections', '(estimate)'], x: 372, hl: true },
  { n: 15, big: '1,500+', text: ['extra deaths', '(estimate)'], x: 776, hl: true },
]
const ROWS = 26
const P = 7.8
</script>

<template>
  <svg viewBox="0 0 877 318" role="img" aria-label="15,841 cases never arrived, about 48,000 contacts were not told in time, an estimated 125,000 extra infections and 1,500 extra deaths">
    <g v-for="g in GROUPS" :key="g.big" :class="{ hl: g.hl }" :transform="`translate(${g.x} 0)`">
      <text class="big" x="0" y="20">{{ g.big }}</text>
      <text v-for="(t, i) in g.text" :key="t" x="0" :y="54 + i * 24">{{ t }}</text>
      <circle v-for="i in g.n" :key="i" :cx="4 + Math.floor((i - 1) / ROWS) * P" :cy="112 + ((i - 1) % ROWS) * P" r="3.1" />
    </g>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
  overflow: visible;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 19px;
  dominant-baseline: central;
}
.big {
  font-size: 32px;
  font-weight: 700;
}
circle {
  fill: var(--outline);
}
.hl .big {
  fill: var(--accent);
}
.hl circle {
  fill: var(--accent);
}
</style>
