<!-- The old elephant and penguin joke, drawn from scratch: DevOps + ML = something with a trunk and flippers. -->
<script setup lang="ts">
import { computed } from 'vue'
import { useSlideContext } from '@slidev/client'

const { $clicks } = useSlideContext()
const born = computed(() => $clicks.value >= 1)
</script>

<template>
  <svg class="animals" viewBox="0 44 875 300" role="img" aria-label="An elephant called DevOps plus a penguin called ML gives a penguin with a trunk and elephant ears, called MLOps">
    <path class="ground" d="M0,300 H875" />
    <!-- elephant -->
    <g class="grey">
      <path d="M52,300 V170 Q52,92 150,92 Q214,92 224,150 V300 H182 V244 H100 V300 z" />
      <path class="tail" d="M54,176 Q30,190 32,220" />
      <path d="M286,150 Q300,214 290,262 Q288,284 306,282" class="trunk" />
      <circle cx="240" cy="136" r="58" />
      <path d="M222,96 Q160,78 160,140 Q162,190 212,184 Q236,150 222,96 z" />
      <path class="tusk" d="M262,184 q16,20 34,12 q-14,-6 -16,-20 z" />
      <circle class="dot" cx="262" cy="124" r="6" />
    </g>
    <text class="op" x="350" y="216">+</text>
    <!-- penguin -->
    <g transform="translate(392 0)">
      <path class="foot" d="M28,300 q0,-16 24,-16 h12 v16 z M112,300 q0,-16 -24,-16 h-12 v16 z" />
      <path class="flip" d="M22,196 Q-10,226 2,262 Q22,246 30,226 z M118,196 Q150,226 138,262 Q118,246 110,226 z" />
      <path class="back" d="M70,96 Q120,96 122,160 Q132,288 70,290 Q8,288 18,160 Q20,96 70,96 z" />
      <path class="belly" d="M70,172 Q108,176 104,232 Q98,280 70,280 Q42,280 36,232 Q32,176 70,172 z" />
      <path class="belly" d="M70,150 Q40,166 38,138 Q40,116 58,120 Q66,122 70,132 Q74,122 82,120 Q100,116 102,138 Q100,166 70,150 z" />
      <circle class="dot" cx="54" cy="136" r="6" /><circle class="dot" cx="86" cy="136" r="6" />
      <path class="beak" d="M58,150 H82 L70,168 z" />
    </g>
    <text class="op" x="592" y="216">=</text>
    <!-- the child -->
    <g v-if="born" transform="translate(674 0)">
      <path class="foot" d="M24,300 q0,-20 28,-20 h14 v20 z M116,300 q0,-20 -28,-20 h-14 v20 z" />
      <path class="flip" d="M22,206 Q-14,232 -2,270 Q22,252 30,232 z M118,206 Q154,232 142,270 Q118,252 110,232 z" />
      <path class="back" d="M70,112 Q118,114 122,172 Q132,288 70,290 Q8,288 18,172 Q22,114 70,112 z" />
      <path class="belly" d="M70,196 Q108,198 104,240 Q98,282 70,282 Q42,282 36,240 Q32,198 70,196 z" />
      <g class="grey">
        <path d="M34,92 Q-44,50 -46,120 Q-40,186 32,164 z M106,92 Q184,50 186,120 Q180,186 108,164 z" />
        <circle cx="70" cy="128" r="50" />
        <path class="trunk small" d="M70,146 Q66,196 84,222 Q98,238 110,220" />
        <circle class="dot" cx="50" cy="118" r="7" /><circle class="dot" cx="90" cy="118" r="7" />
      </g>
    </g>
    <text v-else class="op q" x="744" y="210">?</text>
    <text class="name" x="160" y="332">DevOps</text>
    <text class="name" x="462" y="332">ML</text>
    <text class="name hot" x="744" y="332">MLOps</text>
  </svg>
</template>

<style scoped>
.animals {
  display: block;
  width: 100%;
}
.ground {
  stroke: var(--outline);
  stroke-width: 3px;
}
.grey path,
.grey circle {
  fill: #8d97a3; /* encoding: elephant grey */
  stroke: var(--robot-edge);
  stroke-width: 4px;
  stroke-linejoin: round;
}
.grey .trunk {
  fill: none;
  stroke: #8d97a3; /* encoding: elephant grey */
  stroke-width: 34px;
  stroke-linecap: round;
}
.grey .small {
  stroke-width: 24px;
}
.grey .tail {
  fill: none;
  stroke: #8d97a3; /* encoding: elephant grey */
  stroke-width: 8px;
  stroke-linecap: round;
}
.grey .tusk {
  fill: #fff6e0; /* encoding: ivory */
}
.grey .dot,
.dot {
  fill: #14181d; /* encoding: eyes */
  stroke: none;
}
.back,
.flip {
  fill: #2f3b4a; /* encoding: penguin back */
  stroke: var(--outline);
  stroke-width: 3px;
}
.belly {
  fill: #f4f2ec; /* encoding: penguin belly */
}
.beak,
.foot {
  fill: #f0a02c; /* encoding: beak and feet */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
}
.name {
  font-size: 30px;
  font-weight: 700;
}
.hot {
  fill: var(--accent);
}
.op {
  fill: var(--muted);
  font-size: 76px;
  font-weight: 600;
}
.q {
  fill: var(--accent);
  font-size: 150px;
}
</style>
