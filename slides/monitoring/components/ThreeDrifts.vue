<!-- Three kinds of drift with a diabetes test. A drawing, not data: age to the right, blood sugar up, filled = ill. -->
<script setup lang="ts">
const PTS = [
  [18, 150], [30, 122], [40, 158], [52, 104], [58, 138], [66, 82], [74, 150], [80, 116], [92, 134], [98, 92], [108, 154], [114, 120],
  [122, 74], [130, 140], [138, 104], [148, 126], [36, 90], [104, 50], [86, 62], [142, 44], [62, 52], [150, 84],
]
const RULE = 68
const age = PTS.map(([x, y]) => ({ x: x + 84, y, ill: y < RULE }))
const ILL = [[44, 40], [58, 28], [76, 54], [90, 34], [104, 26], [118, 48], [132, 32], [150, 56], [164, 30], [178, 46], [70, 38], [140, 58], [192, 28], [206, 54], [96, 56], [124, 22]]
const clinic = [...ILL.map(([x, y]) => ({ x, y, ill: true })), ...PTS.filter((p) => p[1] > RULE).slice(0, 5).map(([x, y]) => ({ x: x * 1.6, y, ill: false }))]
const NEW = 38
const rule = [...PTS.map(([x, y]) => [x * 1.35 + 14, y]), ...ILL.slice(0, 9)].map(([x, y]) => ({ x, y, ill: y < NEW, was: y >= NEW && y < RULE }))
const PANELS = [
  { dots: age, now: RULE },
  { dots: clinic, now: RULE },
  { dots: rule, now: NEW },
]
</script>

<template>
  <svg class="drifts" viewBox="0 0 876 202" role="img" aria-label="Three scatter plots of age against blood sugar. In the first the people are older, but the rule is the same. In the second there are many more ill people. In the third the people are the same, but the line between ill and healthy has moved, so some of them get another label.">
    <g v-for="(p, k) in PANELS" :key="k" :transform="`translate(${k * 306} 0)`">
      <path class="axis" d="M2,4 V174 H262" />
      <ellipse v-if="k === 0" class="ghost" cx="84" cy="106" rx="76" ry="66" />
      <line v-if="k === 2" class="oldrule" x1="2" x2="262" :y1="RULE" :y2="RULE" />
      <line class="rule" :class="{ red: k === 2 }" x1="2" x2="262" :y1="p.now" :y2="p.now" />
      <circle v-for="(d, i) in p.dots" :key="i" :class="{ ill: d.ill, was: 'was' in d && d.was }" :cx="d.x" :cy="d.y" r="6.5" />
      <text v-if="k === 0" class="tag" x="34" y="190">before</text>
      <text class="tag" x="262" y="190" :class="{ end: true }">age</text>
    </g>
    <text class="tag" x="10" y="12">blood sugar</text>
  </svg>
</template>

<style scoped>
.drifts {
  display: block;
  width: 100%;
}
.axis {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
}
.ghost {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2.5px;
  stroke-dasharray: 6 6;
}
.rule {
  stroke: var(--ink);
  stroke-width: 3px;
}
.rule.red {
  stroke: var(--accent);
  stroke-width: 5px;
}
.oldrule {
  stroke: var(--outline);
  stroke-width: 2.5px;
  stroke-dasharray: 6 6;
}
circle {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 2px;
}
circle.was {
  stroke: var(--accent);
  stroke-width: 3px;
}
circle.ill {
  fill: var(--ink);
}
.tag {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 17px;
  dominant-baseline: central;
}
.end {
  text-anchor: end;
}
</style>
