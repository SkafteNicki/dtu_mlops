<!--
  Nicki's hierarchy of reproducibility of ML. Level 1 (code) is the base.
    <Pyramid :step="$clicks" />   builds up from the base
    <Pyramid :lit="2" />          small version for level slides
-->
<script setup lang="ts">
const props = defineProps<{ step?: number; lit?: number }>()
const L = [
  { n: 3, name: 'Hardware', what: 'the OS, and the chip', d: 'M190,8 L252,126 H128 Z', y: 84, ly: 66 },
  { n: 2, name: 'Software', what: 'every library, and its version', d: 'M122,138 H258 L316,250 H64 Z', y: 196, ly: 194 },
  { n: 1, name: 'Code', what: 'code, configs, seed', d: 'M58,262 H322 L384,384 H-4 Z', y: 325, ly: 323 },
]
const shown = (n: number) => props.lit !== undefined || (props.step ?? 3) >= n
const on = (n: number) => props.lit === undefined || props.lit === n
</script>

<template>
  <svg v-if="lit" class="mini" viewBox="-10 0 400 392" role="img" :aria-label="`Level ${lit} of the hierarchy`">
    <g v-for="l in L" :key="l.n" :class="{ off: !on(l.n) }"><path :d="l.d" /><text v-if="on(l.n)" class="num" x="190" :y="l.y">{{ l.n }}</text></g>
  </svg>
  <svg v-else class="pyramid" viewBox="-10 0 887 392" role="img" aria-label="Pyramid with three levels. 1, code, is easy to ship. 2, software, is in between. 3, hardware, is hard to ship but highly reproducible.">
    <g v-for="l in L" :key="l.n" class="level" :class="{ hidden: !shown(l.n) }">
      <path :d="l.d" />
      <text class="num" x="190" :y="l.y">{{ l.n }}</text>
      <text class="name" x="425" :y="l.ly - 15">{{ l.name }}</text>
      <text class="what" x="425" :y="l.ly + 19">{{ l.what }}</text>
    </g>
    <g class="scale">
      <path d="M735,372 V20 M724,34 L735,16 L746,34" />
      <text x="757" y="28">highly</text><text x="757" y="52">reproducible</text>
      <text x="757" y="348">easy to ship</text>
    </g>
  </svg>
</template>

<style scoped>
.pyramid { display: block; width: 100%; }
.mini { position: absolute; top: 1.35rem; right: 6.3rem; height: 3.6rem; }
.level { transition: opacity 0.4s; }
.hidden { opacity: 0; }
path { fill: var(--accent); }
.off path { fill: var(--line); }
.off .num { fill: var(--muted); }
text { fill: var(--ink); font-family: var(--font-sans); dominant-baseline: central; }
.num { fill: var(--on-accent); font-size: 50px; font-weight: 700; text-anchor: middle; }
.mini .num { font-size: 96px; }
.name { font-size: 32px; font-weight: 700; }
.what { fill: var(--muted); font-size: 22px; }
.scale path { fill: none; stroke: var(--outline); stroke-width: 3px; }
.scale text { font-size: 20px; }
</style>
