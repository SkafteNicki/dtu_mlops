<!-- What has to be right in ordinary software and in an ML system, after Breck et al. 2017, Fig. 1. -->
<script setup lang="ts">
const id = `df-${Math.random().toString(36).slice(2, 8)}`
</script>

<template>
  <svg class="flow" viewBox="0 0 875 312" role="img" aria-label="Software: code gives a running system. Machine learning: code and training data give a model, live data changes what it does, and live data becomes training data">
    <defs>
      <marker :id="id" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path class="tip" d="M0,0 L10,5 L0,10 z" /></marker>
      <marker :id="`${id}r`" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path class="tipr" d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <text class="head" x="0" y="42">Software</text>
    <rect x="146" y="8" width="130" height="66" rx="5" /><text x="211" y="42">Code</text>
    <rect x="683" y="8" width="190" height="66" rx="5" /><text x="778" y="42">Running system</text>
    <path class="edge" d="M280,42 H675" :marker-end="`url(#${id})`" />
    <text class="note" x="478" y="24">changes when somebody commits</text>
    <path class="rule" d="M0,106 H875" />

    <text class="head" x="0" y="274">ML</text>
    <rect x="146" y="240" width="130" height="66" rx="5" /><text x="211" y="274">Code</text>
    <rect x="364" y="240" width="170" height="66" rx="5" /><text x="449" y="274">Model</text>
    <rect x="683" y="240" width="190" height="66" rx="5" /><text x="778" y="274">Running system</text>
    <path class="edge" d="M280,274 H356" :marker-end="`url(#${id})`" />
    <path class="edge" d="M538,274 H675" :marker-end="`url(#${id})`" />
    <g v-click="1">
      <g class="hot"><rect x="364" y="132" width="170" height="66" rx="5" /><text x="449" y="166">Training data</text></g>
      <path class="edge red" d="M449,200 V232" :marker-end="`url(#${id}r)`" />
      <g class="hot"><rect x="683" y="132" width="190" height="66" rx="5" /><text x="778" y="166">Live data</text></g>
      <path class="edge red" d="M778,200 V232" :marker-end="`url(#${id}r)`" />
    </g>
    <g v-click="2">
      <path class="edge red" d="M679,166 H542" :marker-end="`url(#${id}r)`" />
      <text class="note red" x="609" y="146">tomorrow’s</text>
    </g>
  </svg>
</template>

<style scoped>
.flow {
  display: block;
  width: 100%;
}
rect {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 23px;
  font-weight: 600;
  text-anchor: middle;
  dominant-baseline: central;
}
.head {
  font-size: 28px;
  font-weight: 700;
  text-anchor: start;
}
.note {
  fill: var(--muted);
  font-size: 19px;
  font-weight: 400;
}
.note.red {
  fill: var(--accent);
  font-weight: 600;
}
.hot rect {
  fill: var(--accent);
  stroke: var(--accent);
}
.hot text {
  fill: var(--on-accent);
}
.edge {
  fill: none;
  stroke: var(--muted);
  stroke-width: 3px;
}
.edge.red {
  stroke: var(--accent);
}
.tip {
  fill: var(--muted);
}
.tipr {
  fill: var(--accent);
}
.rule {
  stroke: var(--line);
  stroke-width: 2px;
}
</style>
