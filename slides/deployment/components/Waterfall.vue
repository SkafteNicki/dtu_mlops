<!-- Where the time of one request goes. Bars to scale, milliseconds. First the phone photo, then the same photo shrunk on the phone. -->
<script setup lang="ts">
const props = defineProps<{ step: number }>()
// src: lab/steps.py, median of 25 requests; upload = 5,848,703 bytes at 23 Mbit/s
const BIG = [
  { name: 'upload, 5.8 MB', ms: 2034 },
  { name: 'open the photo', ms: 124 },
  { name: 'rotate and shrink', ms: 158 },
  { name: 'the model', ms: 2.1, hl: true },
]
const TOTAL = BIG.reduce((s, b) => s + b.ms, 0)
const W = 600
const bars = BIG.map((b, i) => ({ ...b, x: (BIG.slice(0, i).reduce((s, c) => s + c.ms, 0) / TOTAL) * W, w: Math.max((b.ms / TOTAL) * W, 3) }))
const fmt = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`)
</script>

<template>
  <svg viewBox="0 0 877 300" role="img" aria-label="Upload takes 2 seconds, opening and shrinking the photo most of half a second, the model a few milliseconds. With a small photo everything takes less than a tenth of a second.">
    <g v-for="(b, i) in bars" :key="b.name" :class="{ hl: b.hl }" :transform="`translate(0 ${i * 48})`">
      <text class="name" x="186" y="19">{{ b.name }}</text>
      <rect :x="200 + b.x" y="0" :width="b.w" height="38" />
      <text class="val" :x="i ? 200 + b.x - 10 : 212" y="19" :class="{ end: i, inside: !i }">{{ fmt(b.ms) }}</text>
    </g>
    <path class="line" d="M0,204 H877" />
    <g :class="{ off: props.step < 2 }" transform="translate(0 226)">
      <text class="name" x="186" y="19">everything, 70 kB</text>
      <rect class="ink" x="200" y="0" :width="(31 / TOTAL) * W" height="38" />
      <text class="val" :x="214 + (31 / TOTAL) * W" y="19">31 ms</text>
      <text class="note" x="330" y="19">the phone shrinks the photo first. Same answer.</text>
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
.name {
  text-anchor: end;
}
.val {
  font-weight: 700;
}
.end {
  text-anchor: end;
}
.inside {
  fill: var(--paper);
}
rect {
  fill: var(--outline);
}
.ink {
  fill: var(--ink);
}
.hl rect {
  fill: var(--accent);
}
.hl text {
  fill: var(--accent);
  font-weight: 700;
}
.line {
  stroke: var(--line);
  stroke-width: 2px;
}
.off {
  visibility: hidden;
}
</style>
