<!-- Reproducibility spectrum, redrawn after Peng 2011, Fig. 1, with an ML example at both ends. -->
<script setup lang="ts">
const BOX = [
  { x: 0, w: 150, a: 'Paper', b: 'only' },
  { x: 166, w: 150, a: '+ code', b: '' },
  { x: 332, w: 150, a: '+ code', b: 'and data' },
  { x: 498, w: 195, a: '+ environment,', b: 'ready to run' },
  { x: 709, w: 168, a: 'Full', b: 'replication' },
]
</script>

<template>
  <svg class="spectrum" viewBox="0 0 877 366" role="img" aria-label="Spectrum from paper only, via code, code and data, and a runnable environment, to full replication">
    <defs>
      <linearGradient id="repro-spectrum" x1="0" x2="1"><stop offset="0" stop-color="var(--line)" /><stop offset="1" stop-color="var(--accent)" /></linearGradient>
    </defs>
    <g v-for="(b, i) in BOX" :key="i">
      <rect :x="b.x" y="2" :width="b.w" height="92" rx="5" :class="{ today: i === 3 }" />
      <text class="name" :class="{ inv: i === 3 }" :x="b.x + b.w / 2" :y="b.b ? 34 : 48">{{ b.a }}</text>
      <text class="name" :class="{ inv: i === 3 }" :x="b.x + b.w / 2" y="62">{{ b.b }}</text>
    </g>
    <path class="bar" fill="url(#repro-spectrum)" d="M0,112 H846 V103 L877,121 L846,139 V130 H0 Z" />
    <text class="sub" x="0" y="160">not reproducible</text>
    <text class="sub end" x="877" y="160">gold standard</text>
    <g v-click="1">
      <path class="rule" d="M0,196 H420" />
      <text class="q" x="0" y="222">Same weights?</text>
      <text class="mono" x="0" y="264">w = [0.0542, …]</text>
      <text class="mono" x="0" y="294">w = [0.0542, …]</text>
      <text class="ok" x="216" y="279">✓</text>
      <text class="sub" x="0" y="338">What you need to find a bug.</text>
    </g>
    <g v-click="2">
      <path class="rule hot" d="M457,196 H877" />
      <text class="q" x="457" y="222">Same conclusion?</text>
      <g class="err">
        <path d="M480,264 H700 M480,255 V273 M700,255 V273" /><circle cx="590" cy="264" r="8" />
        <path d="M500,296 H730 M500,287 V305 M730,287 V305" /><circle cx="615" cy="296" r="8" />
      </g>
      <text class="ok" x="770" y="279">✓</text>
      <text class="sub" x="457" y="338">What you need to believe a paper.</text>
    </g>
  </svg>
</template>

<style scoped>
.spectrum { display: block; width: 100%; }
rect { fill: var(--surface); stroke: var(--outline); stroke-width: 2px; }
.today { fill: var(--accent); stroke: var(--accent); }
text { fill: var(--ink); font-family: var(--font-sans); font-size: 21px; dominant-baseline: central; }
.name { font-weight: 600; text-anchor: middle; }
.inv { fill: var(--on-accent); }
.sub { fill: var(--muted); font-size: 20px; }
.end { text-anchor: end; }
.q { font-size: 27px; font-weight: 700; }
.mono { font-family: var(--font-mono); font-size: 19px; }
.ok { fill: var(--accent); font-size: 38px; font-weight: 700; }
.rule { stroke: var(--ink); stroke-width: 2px; }
.rule.hot { stroke: var(--accent); }
.err path { fill: none; stroke: var(--outline); stroke-width: 3.5px; }
.err circle { fill: var(--accent); }
</style>
