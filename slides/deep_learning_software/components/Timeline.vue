<!-- Ideas above the axis, software below it (step 1). Bands are the three waves of Goodfellow et al., section 1.2.1. -->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 1 })
const x = (year: number) => 30 + (year - 1940) * 9.4
const WAVES: [string, number, number][] = [
  ['cybernetics', 1941, 1969],
  ['connectionism', 1980, 1995.5],
  ['deep learning', 2006, 2028],
]
const EARLY: [number, string][] = [
  [1943, 'artificial neuron'],
  [1958, 'perceptron'],
  [1986, 'backpropagation'],
  [1998, 'LeNet'],
]
// [year, name, y of the label]
const LATE: [number, string, number][] = [
  [2006, 'deep belief nets', 126],
  [2012, 'AlexNet', 88],
  [2017, 'Transformer', 50],
  [2022, 'ChatGPT', 14],
]
const SOFTWARE: [number, string][] = [
  [2007, 'CUDA'],
  [2010, 'Theano'],
  [2015, 'TensorFlow'],
  [2017, 'PyTorch'],
  [2018, 'JAX'],
]
</script>

<template>
  <svg class="timeline" viewBox="0 0 877 400" role="img" aria-label="Timeline from 1943 to 2022. The ideas go back to 1943, the software starts in 2007.">
    <g v-for="[name, a, b] in WAVES" :key="name" class="wave">
      <rect :x="x(a)" y="208" :width="x(b) - x(a)" height="32" />
      <text :x="(x(a) + x(b)) / 2" y="225">{{ name }}</text>
    </g>
    <path class="axis" d="M20,224 H40 M314,224 H406 M552,224 H650" />
    <g v-for="[year, name] in EARLY" :key="year">
      <path class="tick" :d="`M${x(year)},${year === 1998 ? 224 : 208} V190`" />
      <text class="year" :class="{ first: year < 1960, shift: year === 1943 }" :x="x(year)" y="152">{{ year }}</text>
      <text :class="{ first: year < 1960, shift: year === 1943 }" :x="x(year)" y="176">{{ name }}</text>
    </g>
    <g v-for="[year, name, y] in LATE" :key="year" :class="{ hot: year === 2012 }">
      <path class="tick" :d="`M${x(year)},208 V${y - 9}`" />
      <text class="end" :x="x(year) - 8" :y="y">
        <tspan>{{ name }}</tspan>
        <tspan class="year" dx="8">{{ year }}</tspan>
      </text>
    </g>
    <g class="soft" :class="{ off: step < 1 }">
      <text class="head" x="30" y="300">Software you can build on</text>
      <text class="first" x="30" y="330">Nothing on this list for the first 64 years.</text>
      <g v-for="([year, name], i) in SOFTWARE" :key="name">
        <path class="tick" :d="`M${x(year)},240 V${280 + i * 27}`" />
        <text class="end strong" :x="x(year) - 8" :y="273 + i * 27">
          <tspan>{{ name }}</tspan>
          <tspan class="year" dx="8">{{ year }}</tspan>
        </text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.timeline {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 19px;
  text-anchor: middle;
  dominant-baseline: central;
}
.year {
  fill: var(--muted);
  font-size: 17px;
}
.first {
  text-anchor: start;
}
text.first {
  transform: translateX(-10px);
}
text.first.shift {
  transform: translateX(-34px);
}
.end {
  text-anchor: end;
}
.wave rect {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.axis,
.tick {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
}
.axis {
  stroke-dasharray: 4 6;
}
.hot text {
  fill: var(--accent);
  font-size: 23px;
  font-weight: 700;
}
.hot .tick {
  stroke: var(--accent);
  stroke-width: 3px;
}
.soft {
  transition: opacity 0.3s;
}
.off {
  opacity: 0;
}
.soft .tick {
  stroke: var(--accent);
}
.strong {
  font-weight: 700;
}
.head {
  fill: var(--accent);
  font-size: 27px;
  font-weight: 700;
  text-anchor: start;
  transform: translateX(-10px);
}
</style>
