<!--
  24 US hospitals, spring 2020, weekly values from Wong et al., JAMA Netw Open 2021, aligned at each hospital's first
  COVID-19 patient. Both lines are indexed: the average of the eight weeks before week 0 is 100. step 1 adds the alarms.
-->
<script setup lang="ts">
defineProps<{ step: number }>()

const CENSUS = [10302, 10105, 10183, 10364, 10245, 10159, 10001, 10189, 9830, 8593, 6861, 6634, 6475, 6536]
const ALERTS = [881, 863, 899, 936, 983, 953, 956, 894, 921, 911, 1042, 1363, 1478, 1504]
const index = (v: number[]) => {
  const before = v.slice(0, 8).reduce((a, b) => a + b) / 8
  return v.map((n) => (n / before) * 100)
}
const x = (i: number) => 66 + i * 38
const y = (v: number) => 340 - (v / 180) * 320
const path = (v: number[]) => index(v).map((n, i) => `${i ? 'L' : 'M'}${x(i)},${y(n).toFixed(1)}`).join('')
</script>

<template>
  <svg class="sepsis" viewBox="0 0 720 384" role="img" aria-label="Patients fall by about a third after the first COVID-19 patient, while sepsis alarms per day rise by more than half.">
    <g v-for="t in [50, 100, 150]" :key="t">
      <line class="grid" x1="60" :x2="x(13)" :y1="y(t)" :y2="y(t)" />
      <text class="tick" x="50" :y="y(t)">{{ t }}</text>
    </g>
    <line class="base" x1="60" :x2="x(13)" :y1="y(0)" :y2="y(0)" />
    <line class="first" :x1="x(8)" :x2="x(8)" y1="26" :y2="y(0)" />
    <text class="event left" x="0" y="12">before = 100</text>
    <text class="event" :x="x(8)" y="12">first COVID-19 patient</text>
    <path class="census" :d="path(CENSUS)" />
    <text class="end" :x="x(13) + 14" :y="y(64) - 10">patients</text>
    <text class="end small" :x="x(13) + 14" :y="y(64) + 18">in hospital</text>
    <g v-if="step > 0">
      <path class="alerts" :d="path(ALERTS)" />
      <text class="end red" :x="x(13) + 14" :y="y(163) - 6">alarms</text>
      <text class="end small red" :x="x(13) + 14" :y="y(163) + 24">per day</text>
    </g>
    <text v-else class="ask" :x="x(11)" :y="y(135)">alarms?</text>
    <text class="week begin" x="0" y="366">8 weeks before</text>
    <text class="week" :x="x(8)" y="366">0</text>
    <text class="week" :x="x(13)" y="366">5 weeks after</text>
  </svg>
</template>

<style scoped>
.sepsis {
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
.base {
  stroke: var(--outline);
  stroke-width: 2px;
}
.tick,
.week {
  fill: var(--muted);
  font-size: 24px;
  text-anchor: middle;
}
.tick {
  text-anchor: end;
}
.week.begin {
  text-anchor: start;
}
.first {
  stroke: var(--outline);
  stroke-width: 2px;
  stroke-dasharray: 6 6;
}
.event {
  fill: var(--muted);
  font-size: 24px;
  text-anchor: middle;
}
.event.left {
  text-anchor: start;
}
.census,
.alerts {
  fill: none;
  stroke-width: 5px;
  stroke-linejoin: round;
}
.census {
  stroke: var(--ink);
}
.alerts {
  stroke: var(--accent);
}
.end {
  font-size: 31px;
  font-weight: 700;
}
.end.small {
  font-size: 24px;
  font-weight: 400;
}
.red {
  fill: var(--accent);
}
.ask {
  fill: var(--accent);
  font-size: 30px;
  font-weight: 700;
  text-anchor: middle;
}
</style>
