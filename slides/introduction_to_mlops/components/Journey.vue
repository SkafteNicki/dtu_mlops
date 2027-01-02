<!--
  The same project twice, after Full Stack Deep Learning 2022, lecture 1.
    <Journey />        as taught: a line that ends in a report
    <Journey loop />   in the real world: deploy, user and monitor feed back into the data
-->
<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ loop?: boolean }>()
const id = `jrn-${Math.random().toString(36).slice(2, 8)}`
const R = 56
type P = { l: string[]; x: number; y: number; hot?: boolean }
const NODES = computed<Record<string, P>>(() => {
  const [a, b] = props.loop ? [128, 62] : [130, 130]
  const base: Record<string, P> = {
    select: { l: ['Select', 'problem'], x: 60, y: a },
    collect: { l: ['Collect', 'data'], x: 211, y: a },
    clean: { l: ['Clean &', 'label'], x: 362, y: b },
    develop: { l: ['Develop', 'model'], x: 513, y: b, hot: !props.loop },
    eval: { l: ['Evaluate'], x: 664, y: a },
    report: { l: ['Report'], x: 815, y: a },
  }
  if (!props.loop) return base
  return { ...base, monitor: { l: ['Monitor'], x: 310, y: 300, hot: true }, deploy: { l: ['Deploy'], x: 565, y: 300, hot: true } }
})
const EDGES = computed(() => {
  const line = [['select', 'collect'], ['collect', 'clean'], ['clean', 'develop'], ['develop', 'eval'], ['eval', 'report']]
  return props.loop ? [...line, ['eval', 'deploy'], ['monitor', 'collect']] : line
})
const seg = ([a, b]: string[]) => {
  const p = NODES.value[a]
  const q = NODES.value[b]
  const d = Math.hypot(q.x - p.x, q.y - p.y)
  const [ux, uy] = [(q.x - p.x) / d, (q.y - p.y) / d]
  return `M${p.x + ux * R},${p.y + uy * R} L${q.x - ux * (R + 7)},${q.y - uy * (R + 7)}`
}
</script>

<template>
  <svg class="journey" :viewBox="loop ? '0 0 875 400' : '0 0 875 262'" role="img" :aria-label="loop ? 'Machine learning in the real world: a loop' : 'Machine learning as we teach it: a line'">
    <defs>
      <marker :id="id" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path class="tip" d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <g v-if="loop" class="value">
      <rect x="222" y="222" width="431" height="172" rx="8" />
      <text x="437" y="374">This is what creates value</text>
      <mdi-account x="407" y="268" width="62" height="62" />
      <path class="edge" :marker-end="`url(#${id})`" d="M509,300 H478" />
      <path class="edge" :marker-end="`url(#${id})`" d="M404,300 H375" />
    </g>
    <path v-for="e in EDGES" :key="e.join()" class="edge" :d="seg(e)" :marker-end="`url(#${id})`" />
    <path v-if="!loop" class="edge dash" d="M480,84 C462,24 560,22 545,77" :marker-end="`url(#${id})`" />
    <g v-for="(n, k) in NODES" :key="k" :class="{ hot: n.hot }">
      <circle :cx="n.x" :cy="n.y" :r="R" />
      <text v-for="(t, i) in n.l" :key="t" :x="n.x" :y="n.y + (i - (n.l.length - 1) / 2) * 24">{{ t }}</text>
    </g>
    <text v-if="!loop" class="note" x="513" y="222">all of the fun is here</text>
    <text v-if="!loop" class="note grey" x="815" y="222">a grade</text>
  </svg>
</template>

<style scoped>
.journey {
  display: block;
  width: 100%;
}
circle {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  font-weight: 600;
  text-anchor: middle;
  dominant-baseline: central;
}
.hot circle {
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
.dash {
  stroke-dasharray: 7 6;
}
.tip {
  fill: var(--muted);
}
.value rect {
  fill: none;
  stroke: var(--accent);
  stroke-width: 2.5px;
  stroke-dasharray: 8 6;
}
.value text {
  fill: var(--accent);
  font-size: 24px;
  font-weight: 700;
}
.value svg {
  color: var(--ink);
}
.note {
  fill: var(--accent);
  font-size: 22px;
}
.grey {
  fill: var(--muted);
}
</style>
