<!-- Screenings done with the model. Points: 7,651 patients (Mar 2020), 200,000 (May 2023), 600,000 (Oct 2024), 1 million (Sep 2026). -->
<script setup lang="ts">
const X = (year: number) => 40 + ((year - 2016) / 10.9) * 790
const Y = (n: number) => 330 - (n / 1_000_000) * 270
const P: [number, number][] = [[2016.9, 0], [2020.2, 7651], [2023.4, 200_000], [2024.8, 600_000], [2026.7, 1_000_000]]
const line = P.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(' ')
</script>

<template>
  <svg class="million" viewBox="0 0 875 384" role="img" aria-label="Screenings with the model over ten years: almost none until 2020, one million in 2026">
    <polygon class="area" :points="`${line} ${X(2026.7)},330 ${X(2016.9)},330`" />
    <polyline class="line" :points="line" />
    <path class="axis" d="M30,330 H862" />
    <text v-for="y in [2016, 2018, 2020, 2022, 2024, 2026]" :key="y" class="yr" :x="X(y)" y="358">{{ y }}</text>
    <circle v-for="[x, y] in P" :key="x" :cx="X(x)" :cy="Y(y)" r="8" />
    <g class="call">
      <path :d="`M${X(2016.9)},318 V214`" /><text :x="X(2016.9) - 60" y="172">The paper:</text><text :x="X(2016.9) - 60" y="198">as good as eye doctors</text>
      <path :d="`M${X(2019.3)},324 V282`" /><text class="hot" :x="X(2019.3) - 60" y="264">“Unreadable”</text>
    </g>
    <text class="end" :x="X(2023.4) - 14" :y="Y(200_000) - 12">200,000</text>
    <text class="end" :x="X(2024.8) - 14" :y="Y(600_000) - 6">600,000</text>
    <text class="end" :x="X(2026.7) - 290" :y="Y(1_000_000) - 4">screenings</text>
    <text class="end big" :x="X(2026.7) - 18" :y="Y(1_000_000) - 4">1,000,000+</text>
  </svg>
</template>

<style scoped>
.million {
  display: block;
  width: 100%;
}
.area {
  fill: var(--accent);
  opacity: 0.16;
}
.line {
  fill: none;
  stroke: var(--accent);
  stroke-width: 5px;
}
circle {
  fill: var(--accent);
}
.axis,
.call path {
  stroke: var(--outline);
  stroke-width: 2.5px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
}
.yr {
  fill: var(--muted);
  text-anchor: middle;
}
.end {
  font-size: 24px;
  font-weight: 600;
  text-anchor: end;
}
.big {
  fill: var(--accent);
  font-size: 52px;
  font-weight: 700;
}
.hot {
  fill: var(--accent);
  font-weight: 600;
}
</style>
