<!-- 29 teams, one data set: odds ratio and 95% interval per team, sorted. Data: Silberzahn et al. 2018, Table 3. -->
<script setup lang="ts">
// [odds ratio, low, high, significant positive effect]
const T = [
  [1.18, 0.95, 1.41], [1.28, 0.77, 2.13], [1.21, 0.97, 1.46], [1.21, 1.2, 1.21], [1.25, 1.05, 1.49], [1.03, 1.01, 1.05], [1.34, 1.1, 1.63], [1.28, 1.04, 1.57], [1.12, 0.88, 1.43], [1.39, 1.1, 1.75], [1.39, 1.17, 1.65], [1.02, 1.0, 1.03], [1.31, 1.09, 1.57], [1.38, 1.1, 1.75], [1.48, 1.2, 1.84], [0.96, 0.77, 1.18], [1.1, 0.98, 1.27], [1.31, 1.1, 1.56], [1.38, 1.11, 1.72], [1.42, 1.19, 1.71], [1.38, 1.12, 1.71], [2.88, 1.03, 11.47], [1.71, 1.7, 1.72], [0.89, 0.49, 1.6], [2.93, 0.11, 78.66], [1.41, 1.13, 1.75], [1.32, 1.06, 1.63], [1.4, 1.15, 1.71], [1.3, 1.08, 1.56],
].sort((a, b) => a[0] - b[0]) // prettier-ignore
const MAX = 3.3
const y = (v: number) => 296 - ((Math.min(v, MAX) - 0.4) / (MAX - 0.4)) * 270
const x = (i: number) => 172 + i * 24.6
const sig = (t: number[]) => t[1] > 1
</script>

<template>
  <svg class="analysts" viewBox="0 0 877 330" role="img" aria-label="Odds ratios of 29 teams, sorted, from 0.89 to 2.93. Twenty intervals lie above 1 and nine include 1.">
    <text class="ax" x="140" :y="y(3)">3× as likely</text>
    <text class="ax" x="140" :y="y(2)">2× as likely</text>
    <text class="ax ink" x="140" :y="y(1)">equally likely</text>
    <path class="grid" :d="`M156,${y(3)} H877 M156,${y(2)} H877`" />
    <path class="one" :d="`M156,${y(1)} H877`" />
    <g v-for="(t, i) in T" :key="i" :class="{ sig: sig(t) }">
      <path class="ci" :d="`M${x(i)},${y(t[1])} V${y(t[2])}`" />
      <path v-if="t[2] > MAX" class="more" :d="`M${x(i) - 6},${y(MAX) + 9} l6,-9 l6,9`" />
      <circle :cx="x(i)" :cy="y(t[0])" r="7" />
    </g>
    <text class="ax mid" x="516" y="318">29 teams of analysts, sorted</text>
  </svg>
</template>

<style scoped>
.analysts { display: block; width: 100%; }
text { fill: var(--muted); font-family: var(--font-sans); font-size: 19px; dominant-baseline: central; }
.ax { text-anchor: end; }
.mid { text-anchor: middle; }
.ink { fill: var(--ink); font-weight: 600; }
.grid { stroke: var(--line); stroke-width: 1.5px; }
.one { stroke: var(--ink); stroke-width: 2px; stroke-dasharray: 7 6; }
.ci, .more { fill: none; stroke: var(--outline); stroke-width: 4px; }
circle { fill: var(--paper); stroke: var(--outline); stroke-width: 3.5px; }
.sig .ci, .sig .more { stroke: var(--accent); }
.sig circle { fill: var(--accent); stroke: var(--accent); }
</style>
