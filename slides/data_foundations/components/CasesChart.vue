<!-- New COVID-19 cases in the UK as published each day, 28 September to 4 October 2020. The weekend appears on click. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
// src: JHU CSSE daily reports, difference between the published totals of two days
const DAYS = [
  ['Mon', 4049],
  ['Tue', 7157],
  ['Wed', 7119],
  ['Thu', 6933],
  ['Fri', 6988],
  ['Sat', 12884],
  ['Sun', 22969],
] as const
const H = 306
const y = (v: number) => (v / 23500) * 264
</script>

<template>
  <svg viewBox="0 0 877 346" role="img" aria-label="Bar chart: about 7,000 new cases a day from Tuesday to Friday, then 12,884 on Saturday and 22,969 on Sunday">
    <g v-for="([d, v], i) in DAYS" :key="d" :transform="`translate(${14 + i * 124} 0)`">
      <g :class="{ hidden: i > 4 && !shown, late: i > 4 }">
        <rect :y="H - y(v)" width="100" :height="y(v)" />
        <text class="num" x="50" :y="H - y(v) - 16">{{ v.toLocaleString('en-US') }}</text>
      </g>
      <text v-if="i > 4 && !shown" class="q" x="50" y="250">?</text>
      <text class="day" x="50" y="330">{{ d }}</text>
    </g>
    <path class="axis" :d="`M0,${H} H877`" />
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
.late rect {
  fill: var(--accent);
}
.late .num {
  fill: var(--accent);
}
.axis {
  stroke: var(--ink);
  stroke-width: 2px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
  text-anchor: middle;
  dominant-baseline: central;
}
.num {
  font-size: 26px;
  font-weight: 700;
}
.q {
  fill: var(--accent);
  font-size: 80px;
  font-weight: 700;
}
.day {
  fill: var(--muted);
}
.hidden {
  visibility: hidden;
}
</style>
