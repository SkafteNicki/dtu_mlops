<!-- Cover: opening day. The model behind a counter, strangers with phones in line. Only the first one brought a hand. -->
<script setup lang="ts">
import scissors from '../images/scissors.jpg'
import lizard from '../images/lizard.jpg'
</script>

<template>
  <svg
    class="cover-scene"
    viewBox="0 0 560 480"
    role="img"
    aria-label="A robot behind a shop counter with the sign predictions, open 24/7. Three phones with legs stand in line. The first shows a hand, the second a lizard, the third a PDF called my CV."
  >
    <!-- the shop -->
    <path class="post" d="M22,96 V440 M236,96 V440" />
    <g class="awning">
      <path v-for="i in 6" :key="i" :class="{ alt: i % 2 }" :d="`M${4 + (i - 1) * 42},60 h42 v44 q-21,22 -42,0 z`" />
    </g>
    <rect class="board" x="4" y="14" width="252" height="50" rx="5" />
    <text class="sign" x="130" y="40">PREDICTIONS</text>
    <g transform="translate(30 132) scale(0.98)"><Robot bare mood="worried" arms="up" /></g>
    <rect class="counter" x="6" y="318" width="248" height="124" />
    <rect class="top" x="0" y="304" width="262" height="20" rx="4" />
    <text class="mono" x="130" y="362">POST /predict</text>
    <text class="open" x="130" y="402">open 24/7</text>
    <!-- the strangers -->
    <g v-for="(p, i) in [scissors, lizard, '']" :key="i" :transform="`translate(${282 + i * 96} ${246 + (i % 2) * -10})`">
      <path class="leg" d="M24,142 V184 h-12 M58,142 V184 h-12" />
      <rect class="phone" width="82" height="146" rx="13" />
      <rect class="screen" x="7" y="14" width="68" height="116" rx="4" />
      <image v-if="p" :href="p" x="7" y="14" width="68" height="116" preserveAspectRatio="xMidYMid slice" />
      <g v-else>
        <rect class="pdf" x="18" y="34" width="46" height="60" rx="3" />
        <text class="doc" x="41" y="64">PDF</text>
        <text class="file" x="41" y="112">my CV</text>
      </g>
    </g>
    <path class="ground" d="M0,442 H560" />
    <g class="bubble">
      <path d="M306,122 H510 Q526,122 526,138 V178 Q526,194 510,194 H350 L326,226 L326,194 H306 Q290,194 290,178 V138 Q290,122 306,122 Z" />
      <text x="408" y="158">Rock or paper?</text>
    </g>
  </svg>
</template>

<style scoped>
.cover-scene {
  display: block;
  width: 100%;
  max-height: 29rem;
  overflow: visible;
}
text {
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.post {
  stroke: #8a5a33; /* encoding: wood */
  stroke-width: 12px;
}
.awning path {
  fill: #ffffff; /* encoding: striped awning */
  stroke: var(--robot-edge);
  stroke-width: 2.5px;
}
.awning .alt {
  fill: var(--robot);
}
.board {
  fill: #a9713f; /* encoding: wood */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.sign {
  fill: #ffffff; /* encoding: paint on wood */
  font-size: 28px;
  font-weight: 700;
  letter-spacing: 0.04em;
}
.counter {
  fill: #a9713f; /* encoding: wood */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.top {
  fill: #7d5230; /* encoding: wood */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.mono {
  fill: #ffffff; /* encoding: paint on wood */
  font-family: var(--font-mono);
  font-size: 22px;
  font-weight: 700;
}
.open {
  fill: #ffffff; /* encoding: paint on wood */
  font-size: 22px;
}
.leg {
  fill: none;
  stroke: var(--robot-metal);
  stroke-width: 8px;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.phone {
  fill: #35302e; /* encoding: a phone */
  stroke: var(--robot-metal);
  stroke-width: 3px;
}
.screen {
  fill: #ffffff; /* encoding: a lit screen */
}
.pdf {
  fill: var(--robot);
}
.doc {
  fill: #ffffff; /* encoding: file icon */
  font-size: 19px;
  font-weight: 700;
}
.file {
  fill: #1a1718; /* encoding: text on a lit screen */
  font-size: 17px;
  font-weight: 600;
}
.ground {
  stroke: var(--outline);
  stroke-width: 3px;
}
.bubble path {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.bubble text {
  fill: var(--ink);
  font-size: 27px;
  font-weight: 600;
}
</style>
