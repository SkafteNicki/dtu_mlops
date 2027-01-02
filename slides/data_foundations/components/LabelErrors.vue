<!-- Label errors found in ten benchmark test sets. src: Northcutt et al. 2021, Table 1. -->
<script setup lang="ts">
const SETS: [string, number][] = [
  ['Quick, Draw!', 10.12],
  ['CIFAR-100', 5.85],
  ['ImageNet', 5.83],
  ['Amazon Reviews', 3.9],
  ['IMDB', 2.9],
  ['Caltech-256', 1.54],
  ['AudioSet', 1.35],
  ['20news', 1.09],
  ['CIFAR-10', 0.54],
  ['MNIST', 0.15],
]
</script>

<template>
  <svg viewBox="0 0 560 390" role="img" aria-label="Bar chart of label errors: from 10.12 percent in Quick, Draw! and 5.83 in ImageNet down to 0.15 in MNIST">
    <g v-for="([name, v], i) in SETS" :key="name" :class="{ hl: name === 'ImageNet' }" :transform="`translate(0 ${i * 39})`">
      <text class="name" x="148" y="17">{{ name }}</text>
      <rect x="160" y="2" :width="v * 32" height="30" />
      <text class="num" :x="168 + v * 32" y="17">{{ v }}%</text>
    </g>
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
  font-size: 20px;
  dominant-baseline: central;
}
.name {
  text-anchor: end;
}
.num {
  font-weight: 700;
}
rect {
  fill: var(--outline);
}
.hl rect,
.hl text {
  fill: var(--accent);
}
.hl .name {
  font-weight: 700;
}
</style>
