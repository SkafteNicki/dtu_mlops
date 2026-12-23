<!--
  The ML lifecycle as a loop: the recurring figure of the course. The same eight stages, in the same place, in every
  deck, so a lit stage always means "we are here".

    <LifecycleLoop />                                        plain
    <LifecycleLoop :highlight="['Monitor', 'Feedback']" />   lights stages, dims the rest
    <LifecycleLoop :notes="{ Data: 'photos of hands' }" />   short label outside a stage
    <LifecycleLoop center="Day 4" :size="300" />             centre text and size in px
-->
<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{ size?: number; highlight?: string[]; notes?: Record<string, string>; center?: string }>(),
  { size: 370, highlight: () => [], notes: () => ({}), center: 'a loop, not a line' },
)

const STAGES = ['Data', 'Experiment', 'Train', 'Evaluate', 'Package', 'Deploy', 'Monitor', 'Feedback']
const C = 200
const R = 190
const r = 104
const hasNotes = computed(() => Object.keys(props.notes).length > 0)
const pad = computed(() => (hasNotes.value ? { x: 200, y: 36 } : { x: 0, y: 0 }))
const viewBox = computed(() => `${-pad.value.x} ${-pad.value.y} ${400 + 2 * pad.value.x} ${400 + 2 * pad.value.y}`)
const width = computed(() => (props.size * (400 + 2 * pad.value.x)) / (400 + 2 * pad.value.y))

const at = (deg: number, rad: number) => {
  const a = (deg * Math.PI) / 180
  return [C + rad * Math.cos(a), C + rad * Math.sin(a)].map((n) => n.toFixed(1))
}
const segments = computed(() =>
  STAGES.map((name, i) => {
    const from = -112.5 + i * 45 + 1.2
    const to = from + 42.6
    const mid = (from + to) / 2
    const cos = Math.cos((mid * Math.PI) / 180)
    const [lx, ly] = at(mid, (R + r) / 2)
    const [nx, ny] = at(mid, R + 14)
    const side = Math.abs(cos) < 0.3 ? 'middle' : cos > 0 ? 'start' : 'end'
    return {
      name,
      lit: props.highlight.includes(name),
      dim: props.highlight.length > 0 && !props.highlight.includes(name),
      d: `M${at(from, R)} A${R},${R} 0 0 1 ${at(to, R)} L${at(to, r)} A${r},${r} 0 0 0 ${at(from, r)} Z`,
      lx,
      ly,
      nx,
      ny,
      side,
      note: props.notes[name],
    }
  }),
)
</script>

<template>
  <!-- Text is styled in CSS: UnoCSS attributify would rewrite presentation attributes such as font-size. -->
  <svg class="loop" :viewBox="viewBox" :style="{ width: `${width}px`, height: `${size}px` }" role="img" aria-label="ML lifecycle">
    <g v-for="s in segments" :key="s.name" :class="{ lit: s.lit, dim: s.dim }">
      <path :d="s.d" />
      <text class="name" :x="s.lx" :y="s.ly">{{ s.name }}</text>
      <text v-if="s.note" class="note" :x="s.nx" :y="s.ny" :style="{ textAnchor: s.side }">{{ s.note }}</text>
    </g>
    <text class="arrow" :x="C" :y="C - 16">↻</text>
    <text class="center" :x="C" :y="C + 30">{{ center }}</text>
  </svg>
</template>

<style scoped>
.loop {
  display: block;
  max-width: 100%;
  margin: 0 auto;
}
path {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.name {
  font-size: 20px;
  font-weight: 600;
}
.note {
  font-size: 19px;
}
.arrow {
  fill: var(--accent);
  font-size: 54px;
}
.center {
  fill: var(--muted);
  font-size: 20px;
}
.lit path {
  fill: var(--accent);
  stroke: var(--accent);
}
.lit .name {
  fill: var(--on-accent);
}
.dim .name,
.dim .note {
  fill: var(--muted);
  opacity: 0.75;
}
</style>
