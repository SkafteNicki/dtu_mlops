<!-- Bits of the number formats: [name, sign, exponent, fraction]. -->
<script setup lang="ts">
const FORMATS: [string, number, number, number][] = [
  ['FP32', 1, 8, 23],
  ['FP16', 1, 5, 10],
  ['bfloat16', 1, 8, 7],
  ['INT8', 1, 0, 7],
]
const kind = (i: number, s: number, e: number) => (i < s ? 'sign' : i < s + e ? 'exp' : 'frac')
</script>

<template>
  <svg class="bits" viewBox="0 0 877 270" role="img" aria-label="FP32: 1 sign, 8 exponent, 23 fraction bits. FP16: 1, 5, 10. bfloat16: 1, 8, 7. INT8: 8 bits.">
    <g v-for="([name, s, e, f], r) in FORMATS" :key="name" :transform="`translate(0 ${r * 59})`">
      <text x="0" y="24">{{ name }}</text>
      <rect v-for="i in s + e + f" :key="i" :class="kind(i - 1, s, e)" :x="104 + (i - 1) * 24" y="2" width="20" height="44" rx="3" />
    </g>
    <g class="key" transform="translate(104 242)">
      <rect class="sign" width="18" height="24" rx="3" /><text x="27" y="13">sign</text>
      <rect class="exp" x="96" width="18" height="24" rx="3" /><text x="123" y="13">exponent: how big can it get?</text>
      <rect class="frac" x="410" width="18" height="24" rx="3" /><text x="437" y="13">digits: how precise is it?</text>
    </g>
  </svg>
</template>

<style scoped>
.bits {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
  font-weight: 600;
  dominant-baseline: central;
}
.key text {
  font-size: 19px;
  font-weight: 400;
}
.sign {
  fill: var(--ink);
}
.exp {
  fill: var(--accent);
}
.frac {
  fill: var(--outline);
}
</style>
