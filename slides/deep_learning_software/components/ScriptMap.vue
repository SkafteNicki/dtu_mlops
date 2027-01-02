<!--
  A minimap of a real script: the course's Rock-Paper-Scissors baseline with multi-GPU, mixed precision, logging and
  checkpointing written by hand. One bar per non-empty line: [indent, length, kind]. It runs with torchrun on PyTorch 2.16.
-->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 1 })
const KINDS: [string, string][] = [
  ['m', 'Multi-GPU'],
  ['c', 'Checkpointing'],
  ['l', 'The loop itself'],
  ['g', 'Logging'],
  ['p', 'Mixed precision'],
  ['d', 'Moving to the GPU'],
  ['y', 'Your data and model'],
]
const LINES: [number, number, string][] = [
  [0, 10, 'g'], [0, 9, 'm'], [0, 12, 'l'], [0, 32, 'm'], [0, 53, 'm'], [0, 59, 'm'], [0, 45, 'y'], [0, 41, 'y'], [0, 25, 'm'], [0, 36, 'm'], [0, 89, 'd'],
  [0, 31, 'p'], [0, 36, 'y'], [0, 39, 'm'], [0, 62, 'y'], [0, 35, 'y'], [0, 78, 'm'], [0, 37, 'y'], [0, 57, 'y'], [0, 59, 'p'], [0, 28, 'c'], [0, 13, 'g'],
  [4, 34, 'c'], [4, 43, 'g'], [0, 54, 'l'], [4, 13, 'l'], [4, 24, 'm'], [4, 11, 'c'], [4, 26, 'l'], [8, 47, 'd'], [8, 21, 'l'], [8, 50, 'p'], [12, 34, 'y'],
  [8, 29, 'l'], [8, 22, 'l'], [8, 15, 'p'], [8, 43, 'c'], [8, 32, 'g'], [12, 60, 'g'], [12, 40, 'g'], [4, 44, 'c'], [8, 26, 'c'], [8, 53, 'c'], [0, 28, 'm'],
] // prettier-ignore
const count = (k: string) => LINES.filter((l) => l[2] === k).length
</script>

<template>
  <svg class="map" viewBox="0 0 877 392" role="img" aria-label="Of 44 lines, 8 are about your data and model. The rest is multi-GPU, checkpointing, the loop, logging, mixed precision and devices.">
    <rect class="page" x="1" y="1" width="420" height="390" rx="6" />
    <rect v-for="([indent, len, kind], i) in LINES" :key="i" class="line" :class="{ hot: kind === 'y' && step >= 1 }" :x="22 + indent * 4.2" :y="16 + i * 8.3" :width="len * 4.2" height="5.6" rx="1.5" />
    <g :class="{ off: step < 1 }">
      <g v-for="([k, name], i) in KINDS" :key="k" :transform="`translate(462 ${12 + i * 54})`" :class="{ hot: k === 'y' }">
        <text x="186" y="20" class="end">{{ name }}</text>
        <rect class="bar" x="198" y="2" :width="count(k) * 16" height="36" />
        <text class="n" :x="208 + count(k) * 16" y="21">{{ count(k) }}{{ k === 'y' ? ' of 44' : '' }}</text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.map {
  display: block;
  width: 100%;
}
.page {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.line,
.bar {
  fill: var(--outline);
  transition: fill 0.3s;
}
.line.hot,
.hot .bar {
  fill: var(--accent);
}
g {
  transition: opacity 0.3s;
}
.off {
  opacity: 0;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  dominant-baseline: central;
}
.end {
  text-anchor: end;
}
.n {
  font-size: 25px;
  font-weight: 700;
}
.hot text {
  fill: var(--accent);
  font-weight: 700;
}
</style>
