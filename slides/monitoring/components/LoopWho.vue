<!-- The loop of the course as seven jobs, and who does each of them. `step` 1 shows who. -->
<script setup lang="ts">
defineProps<{ step: number }>()

const JOBS = [
  { name: 'Notice', sub: 'the drift job', who: 'robot' },
  { name: 'Look', sub: 'broken, or new?', who: 'human' },
  { name: 'Label', sub: '30 photos', who: 'human' },
  { name: 'Retrain', sub: 'one cloud job', who: 'robot' },
  { name: 'Compare', sub: 'the gate', who: 'robot' },
  { name: 'Approve', sub: 'read, then click', who: 'human' },
  { name: 'Deploy', sub: 'new revision', who: 'robot' },
]
const C = { x: 310, y: 200 }
const pos = (i: number) => {
  const a = -Math.PI / 2 + (i * 2 * Math.PI) / 7
  return { x: C.x + 232 * Math.cos(a), y: C.y + 160 * Math.sin(a) }
}
const arrow = (i: number) => {
  const p = (d: number) => {
    const a = -Math.PI / 2 + ((i + d) * 2 * Math.PI) / 7
    return `${(C.x + 232 * Math.cos(a)).toFixed(1)},${(C.y + 160 * Math.sin(a)).toFixed(1)}`
  }
  return `M${p(0.44)} L${p(0.6)}`
}
</script>

<template>
  <svg class="loop" viewBox="0 0 620 404" role="img" aria-label="A loop of seven jobs. Machines notice, retrain, compare and deploy. Humans look, label and approve.">
    <defs>
      <marker id="lw-tip" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="20" markerHeight="20" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <ellipse class="ring" :cx="C.x" :cy="C.y" rx="232" ry="160" />
    <path v-for="(j, i) in JOBS" :key="`a${j.name}`" class="next" :d="arrow(i)" />
    <g v-for="(j, i) in JOBS" :key="j.name" :transform="`translate(${pos(i).x} ${pos(i).y})`" :class="{ human: step > 0 && j.who === 'human' }">
      <rect class="box" x="-74" y="-32" width="148" height="64" rx="9" />
      <text class="name" y="-10">{{ j.name }}</text>
      <text class="sub" y="14">{{ j.sub }}</text>
    </g>
    <template v-if="step > 0">
      <text class="big" :x="C.x" :y="C.y - 26">3 of 7 jobs</text>
      <text class="big" :x="C.x" :y="C.y + 10">need you</text>
    </template>
    <text v-else class="big quiet" :x="C.x" :y="C.y - 6">who does what?</text>
  </svg>
</template>

<style scoped>
.loop {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.ring {
  fill: none;
  stroke: var(--outline);
  stroke-width: 3px;
}
.next {
  fill: none;
  stroke: var(--outline);
  stroke-width: 3px;
  marker-end: url(#lw-tip);
}
marker path {
  fill: var(--outline);
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.name {
  font-size: 23px;
  font-weight: 700;
}
.sub {
  fill: var(--muted);
  font-size: 17px;
}
.big {
  font-size: 30px;
  font-weight: 700;
}
.quiet {
  fill: var(--muted);
  font-weight: 400;
}
.human .box {
  fill: var(--accent);
  stroke: var(--accent);
}
.human text {
  fill: var(--on-accent);
}
</style>
