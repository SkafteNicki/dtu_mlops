<!-- GTA Online: where six minutes went, and what was left after two small patches. -->
<script setup lang="ts">
// src: t0st, "How I cut GTA Online loading times by 70%": 6m flat; 4m30 without the duplicate check; 2m50 without the slow parser; 1m50 without both
const X = 877 / 360
</script>

<template>
  <svg class="gta" viewBox="0 0 877 262" role="img" aria-label="Before: 360 seconds, of which 250 were spent on the price list. After: 110 seconds.">
    <text class="lab" x="0" y="16">Before</text>
    <rect class="base" x="0" y="34" :width="110 * X" height="66" />
    <rect class="hot" :x="110 * X" y="34" :width="250 * X" height="66" />
    <text class="in" :x="55 * X" y="68">everything else</text>
    <text class="in big" :x="235 * X" y="68">one price list: 4 min 10 s</text>
    <text class="end" x="877" y="16">6 min</text>
    <text class="lab" x="0" y="146">After</text>
    <rect class="base" x="0" y="164" :width="110 * X" height="66" />
    <text class="in" :x="55 * X" y="198">everything else</text>
    <text class="end left" :x="110 * X + 16" y="198">1 min 50 s</text>
    <text class="note" x="877" y="182">Same computer, same internet,</text>
    <text class="note" x="877" y="210">same graphics card.</text>
  </svg>
</template>

<style scoped>
.gta {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 23px;
  dominant-baseline: central;
}
.lab {
  font-weight: 600;
}
.base {
  fill: var(--outline);
}
.hot {
  fill: var(--accent);
}
.in {
  font-weight: 600;
  text-anchor: middle;
}
.big {
  fill: var(--on-accent);
  font-size: 30px;
  font-weight: 700;
}
.end {
  font-size: 30px;
  font-weight: 700;
  text-anchor: end;
}
.end.left {
  text-anchor: start;
}
.note {
  fill: var(--muted);
  text-anchor: end;
}
</style>
