<!-- Winning top-5 error in ILSVRC image classification, 2010 to 2017, with the human estimate as a line. -->
<script setup lang="ts">
const BARS: [number, number, string][] = [
  [2010, 28.2, ''],
  [2011, 25.8, ''],
  [2012, 15.3, 'AlexNet'],
  [2013, 11.7, ''],
  [2014, 6.7, 'GoogLeNet'],
  [2015, 3.6, 'ResNet'],
  [2016, 3.0, ''],
  [2017, 2.3, 'SENet'],
]
const K = 9.4
const BASE = 300
</script>

<template>
  <svg class="chart" viewBox="0 0 877 352" role="img" aria-label="Winning top-5 error: 28.2, 25.8, 15.3 for AlexNet, 11.7, 6.7, 3.6, 3.0 and 2.3 percent; humans 5.1 percent">
    <g v-for="([year, err, name], i) in BARS" :key="year" :class="{ hot: year === 2012 }">
      <rect :x="16 + i * 108" :y="BASE - err * K" width="82" :height="err * K" />
      <text class="val" :class="{ low: err < 5.1 }" :x="57 + i * 108" :y="err < 5.1 ? BASE - 5.1 * K - 16 : BASE - err * K - 16">{{ err.toFixed(1) }}%</text>
      <text class="year" :x="57 + i * 108" y="318">{{ year }}</text>
      <text class="name" :x="57 + i * 108" y="341">{{ name }}</text>
    </g>
    <path class="axis" d="M4,300 H873" />
    <path class="human" :d="`M4,${BASE - 5.1 * K} H873`" />
    <text class="label" x="864" :y="BASE - 5.1 * K - 48">a human: 5.1%</text>
    <path class="brace" d="M232,86 V74 H864 V86" />
    <text class="name mid" x="548" y="54">deep learning wins every year</text>
  </svg>
</template>

<style scoped>
.chart {
  display: block;
  width: 100%;
}
rect {
  fill: var(--outline);
}
.hot rect {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  text-anchor: middle;
  dominant-baseline: central;
}
.val {
  font-size: 23px;
  font-weight: 700;
}
.hot .val,
.hot .name {
  fill: var(--accent);
  font-size: 25px;
  font-weight: 700;
}
.year {
  fill: var(--muted);
}
.name {
  font-weight: 600;
}
.axis {
  stroke: var(--ink);
  stroke-width: 2px;
}
.human {
  stroke: var(--ink);
  stroke-width: 2.5px;
  stroke-dasharray: 9 7;
}
.label {
  text-anchor: end;
}
.brace {
  fill: none;
  stroke: var(--muted);
  stroke-width: 2px;
}
</style>
