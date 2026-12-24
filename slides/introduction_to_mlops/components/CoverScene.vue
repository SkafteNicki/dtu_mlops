<!-- Cover: the proud robot throws its model over the wall. The robot on the other side did not ask for it. -->
<template>
  <svg class="cover-scene" viewBox="0 20 576 460" role="img" aria-label="A proud robot throws a model file over a brick wall onto a second robot, who is buried in earlier versions">
    <path class="ground" d="M0,462 H576" />
    <path class="flight" d="M176,196 C216,70 330,44 392,118" />
    <!-- the thrower -->
    <g transform="translate(4 210)"><Robot bare mood="smug" arms="up" badge="99%" /></g>
    <!-- the wall -->
    <g class="wall">
      <rect x="222" y="150" width="58" height="312" />
      <path v-for="r in 11" :key="r" :d="`M222,${150 + r * 26} h58 M${r % 2 ? 251 : 236},${150 + r * 26} v-26 ${r % 2 ? '' : `M266,${150 + r * 26} v-26`}`" />
    </g>
    <!-- the receiver, with the earlier deliveries -->
    <g transform="translate(316 210)"><Robot bare mood="worried" arms="shrug" class="ops" /></g>
    <g v-for="b in BOXES" :key="b.t" :transform="`translate(${b.x} ${b.y}) rotate(${b.a})`" class="box" :class="{ hot: b.hot }">
      <rect :x="-b.w / 2" y="-17" :width="b.w" height="34" rx="4" />
      <text y="1">{{ b.t }}</text>
    </g>
    <g class="bubble">
      <path d="M18,96 h176 q12,0 12,12 v44 q0,12 -12,12 h-84 l-10,24 l-12,-24 h-70 q-12,0 -12,-12 v-44 q0,-12 12,-12 z" />
      <text x="106" y="121">It works.</text>
      <text x="106" y="145">Yours now!</text>
    </g>
  </svg>
</template>

<script setup lang="ts">
const BOXES = [
  { t: 'model_final_v3.pt', x: 420, y: 146, a: 14, w: 200, hot: true },
  { t: 'model_final.pt', x: 366, y: 445, a: 0, w: 166 },
  { t: 'model_v2.pt', x: 510, y: 445, a: 0, w: 120 },
  { t: 'use_this_one.pt', x: 426, y: 411, a: -2, w: 168 },
]
</script>

<style scoped>
.cover-scene {
  display: block;
  width: 100%;
  max-height: 28rem;
}
.ground {
  stroke: var(--ink);
  stroke-width: 4px;
}
.flight {
  fill: none;
  stroke: var(--muted);
  stroke-width: 3px;
  stroke-dasharray: 4 10;
  stroke-linecap: round;
}
.wall rect {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 4px;
}
.wall path {
  stroke: var(--outline);
  stroke-width: 3px;
}
.ops {
  --robot: var(--robot-metal);
}
text {
  font-family: var(--font-mono);
  font-size: 17.5px;
  text-anchor: middle;
  dominant-baseline: central;
}
.box rect {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
}
.box text {
  fill: var(--ink);
}
.hot rect {
  fill: var(--accent);
}
.hot text {
  fill: var(--on-accent);
}
.bubble path {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.bubble text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  font-weight: 600;
}
</style>
