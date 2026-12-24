<!-- The three-circle recipe for a deep learning framework, with the current ingredient lit. -->
<script setup lang="ts">
defineProps<{ on: number }>()
const PARTS = [['Tensors'], ['Hardware', 'acceleration'], ['Automatic', 'differentiation']]
</script>

<template>
  <svg class="parts" viewBox="0 0 132 408" role="img" :aria-label="`Ingredient ${on} of 3: ${PARTS[on - 1].join(' ')}`">
    <g v-for="(p, i) in PARTS" :key="i" :transform="`translate(66 ${66 + i * 138})`" :class="{ on: i + 1 === on }">
      <circle r="63" />
      <text v-for="(t, j) in p" :key="t" :y="(j - (p.length - 1) / 2) * 22">{{ t }}</text>
    </g>
  </svg>
</template>

<style scoped>
.parts {
  display: block;
  width: 128px;
}
circle {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2.5px;
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 17.5px;
  font-weight: 600;
  text-anchor: middle;
  dominant-baseline: central;
}
.on circle {
  fill: var(--accent);
  stroke: var(--accent);
}
.on text {
  fill: var(--on-accent);
}
</style>
