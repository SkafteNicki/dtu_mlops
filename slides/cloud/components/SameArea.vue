<!-- 100 runs of one hour: machines x hours = 100 is a curve, and every rectangle under it has the same area and price. -->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 2 })

const X0 = 66
const Y0 = 392
const px = (hours: number) => X0 + hours * 4.6
const py = (machines: number) => Y0 - machines * 3.65
const curve = Array.from({ length: 100 }, (_, i) => 1 + i).map((h) => `${px(h).toFixed(1)},${py(100 / h).toFixed(1)}`)
const BOXES = [
  { at: 0, h: 100, m: 1, label: '1 VM, 100 hours', x: px(100), y: py(1) - 14, side: 'end' },
  { at: 1, h: 10, m: 10, label: '10 VMs, 10 hours', x: px(10) + 14, y: py(10) - 10, side: 'start' },
  { at: 2, h: 1, m: 100, label: '100 VMs, 1 hour', x: px(1) + 16, y: py(100) + 22, side: 'start' },
]
</script>

<template>
  <svg class="area" viewBox="0 0 540 430" role="img" aria-label="1 VM for 100 hours, 10 VMs for 10 hours and 100 VMs for 1 hour cover the same area">
    <polyline class="curve" :points="curve.join(' ')" />
    <g v-for="b in BOXES" :key="b.at">
      <template v-if="step >= b.at">
        <rect :class="{ hot: b.at === 2 }" :x="X0" :y="py(b.m)" :width="px(b.h) - X0" :height="Y0 - py(b.m)" />
        <text class="label" :class="{ hot: b.at === 2 }" :x="b.x" :y="b.y" :style="{ textAnchor: b.side }">{{ b.label }}</text>
      </template>
    </g>
    <path class="axis" :d="`M${X0},14 V${Y0} H532`" />
    <text class="tick" :x="px(100)" :y="Y0 + 28" style="text-anchor: end">100 hours</text>
    <text class="tick" :x="X0 - 8" :y="py(100) + 6" style="text-anchor: end">100</text>
    <text class="tick" :x="X0 - 8" :y="py(50) + 6" style="text-anchor: end">VMs</text>
  </svg>
</template>

<style scoped>
.area {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
}
.tick {
  fill: var(--muted);
  font-size: 20px;
}
.label {
  font-weight: 600;
}
.label.hot {
  fill: var(--accent);
  font-size: 28px;
}
rect {
  fill: var(--outline);
}
rect.hot {
  fill: var(--accent);
}
.curve {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
  stroke-dasharray: 5 6;
}
.axis {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2px;
}
</style>
