<!-- src: Buehler, Griffin & Ross 1994, Study 1, Table 1. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
const k = 9.6
</script>

<template>
  <svg viewBox="0 0 877 262" role="img" aria-label="Bar chart. Best guess 34 days, guess if everything goes wrong 49 days, reality 56 days.">
    <g class="bar"><text x="0" y="36">Their best guess</text><rect x="240" y="8" :width="33.9 * k" height="56" /><text class="n" :x="252 + 33.9 * k" y="36">34 days</text></g>
    <g class="bar"><text x="0" y="116">Their guess if</text><text x="0" y="142">everything goes wrong</text><rect x="240" y="101" :width="48.6 * k" height="56" /><text class="n" :x="252 + 48.6 * k" y="129">49 days</text></g>
    <g class="bar real">
      <text x="0" y="222">What happened</text>
      <template v-if="shown"><rect x="240" y="194" :width="55.5 * k" height="56" /><text class="n" x="256" y="222">56 days</text></template>
      <template v-else><rect class="open" x="240" y="194" width="560" height="56" /><text class="n q" x="520" y="222">?</text></template>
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
  font-size: 23px;
  dominant-baseline: central;
}
rect {
  fill: var(--outline);
}
.n {
  font-size: 28px;
  font-weight: 700;
}
.real rect {
  fill: var(--accent);
}
.real .open {
  fill: none;
  stroke: var(--accent);
  stroke-width: 2.5px;
  stroke-dasharray: 8 7;
}
.real .n {
  fill: var(--on-accent);
}
.real .q {
  fill: var(--accent);
  font-size: 40px;
}
</style>
