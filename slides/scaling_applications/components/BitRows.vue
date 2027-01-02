<!-- The three float formats from Day 1, bit by bit. -->
<script setup lang="ts">
const F: [string, number, number][] = [
  ['FP32', 8, 23],
  ['FP16', 5, 10],
  ['bfloat16', 8, 7],
]
</script>

<template>
  <svg class="rows" viewBox="0 0 877 156" role="img" aria-label="FP32 has 8 exponent bits and 23 digits, FP16 has 5 and 10, bfloat16 has 8 and 7">
    <g v-for="([n, e, f], r) in F" :key="n" :transform="`translate(0 ${r * 42})`">
      <text class="n" x="0" y="19">{{ n }}</text>
      <rect v-for="i in 1 + e + f" :key="i" :class="i === 1 ? 's' : i <= 1 + e ? 'e' : 'f'" :x="110 + (i - 1) * 24" y="3" width="20" height="32" rx="3" />
    </g>
    <g transform="translate(110 132)">
      <rect class="e" width="18" height="22" rx="3" /><text x="26" y="12">how big can it get?</text>
      <rect class="f" x="230" width="18" height="22" rx="3" /><text x="256" y="12">how precise is it?</text>
    </g>
  </svg>
</template>

<style scoped>
.rows {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  dominant-baseline: central;
}
.n {
  font-size: 23px;
  font-weight: 700;
}
.s {
  fill: var(--ink);
}
.e {
  fill: var(--accent);
}
.f {
  fill: var(--outline);
}
</style>
