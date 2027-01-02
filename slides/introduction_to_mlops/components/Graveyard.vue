<!-- Tools that are gone, one that moved, and the ghost of technical debt (the old deck's ghost said "Technical depth"). -->
<template>
  <svg class="yard" viewBox="0 18 875 306" role="img" aria-label="A graveyard for tools at night. A ghost says: I am your technical debt">
    <rect class="sky" width="875" height="340" rx="8" />
    <circle class="moon" cx="800" cy="58" r="32" />
    <path class="hill" d="M0,286 Q220,254 440,280 T875,270 V332 q0,8 -8,8 H8 q-8,0 -8,-8 z" />
    <g v-for="s in STONES" :key="s.n" :transform="`translate(${s.x} ${s.y}) rotate(${s.a})`" class="stone">
      <path :d="`M${-s.w / 2},0 V-100 Q${-s.w / 2},-150 0,-150 Q${s.w / 2},-150 ${s.w / 2},-100 V0 z`" />
      <text class="rip" y="-116">R.I.P.</text>
      <text class="n" y="-82">{{ s.n }}</text>
      <text y="-54">{{ s.d }}</text>
      <text class="c" y="-24">{{ s.c }}</text>
    </g>
    <!-- DVC only moved house -->
    <g transform="translate(494 296) rotate(-3)" class="sign">
      <path class="post" d="M0,0 V-70" />
      <rect x="-76" y="-132" width="152" height="66" rx="4" />
      <text class="n" y="-109">DVC</text>
      <text y="-83">moved to lakeFS</text>
    </g>
    <!-- ghost -->
    <g transform="translate(706 150)" class="ghost">
      <path d="M-52,132 Q-60,-62 0,-62 Q60,-62 52,132 Q40,112 26,132 Q13,112 0,132 Q-13,112 -26,132 Q-40,112 -52,132 z" />
      <circle cx="-17" cy="-14" r="8" /><circle cx="19" cy="-14" r="8" />
      <path class="grin" d="M-18,12 Q2,34 22,12" />
    </g>
    <g class="bub">
      <path d="M452,24 h176 q12,0 12,12 v52 q0,6 -6,10 l24,26 l-46,-24 h-160 q-12,0 -12,-12 v-52 q0,-12 12,-12 z" />
      <text x="540" y="49">Boo. I am your</text>
      <text class="b" x="540" y="76">technical debt</text>
    </g>
  </svg>
</template>

<script setup lang="ts">
const STONES = [
  { n: 'TorchServe', d: '2019–2025', c: 'archived', x: 116, y: 300, a: -3, w: 156 },
  { n: 'Neptune', d: '– 2026', c: 'bought, shut down', x: 312, y: 306, a: 2, w: 174 },
]
</script>

<style scoped>
.yard {
  display: block;
  width: 100%;
}
.sky {
  fill: #1b2130; /* encoding: night sky */
}
.moon {
  fill: #f2e7c3; /* encoding: moon */
}
.hill {
  fill: #2f3a33; /* encoding: grass at night */
}
.stone path {
  fill: #a9acb1; /* encoding: gravestone */
  stroke: #0f1218; /* encoding: outline at night */
  stroke-width: 4px;
}
text {
  fill: #14171d; /* encoding: engraving */
  font-family: var(--font-sans);
  font-size: 19px;
  text-anchor: middle;
  dominant-baseline: central;
}
.rip {
  font-size: 20px;
  letter-spacing: 0.12em;
}
.n {
  font-size: 25px;
  font-weight: 700;
}
.post {
  stroke: #8a6a45; /* encoding: wood */
  stroke-width: 12px;
}
.sign rect {
  fill: #c79f6b; /* encoding: wood */
  stroke: #0f1218; /* encoding: outline at night */
  stroke-width: 3px;
}
.ghost path {
  fill: #f6f6f4; /* encoding: ghost */
}
.ghost circle {
  fill: #14171d; /* encoding: ghost eyes */
}
.ghost .grin {
  fill: none;
  stroke: #14171d; /* encoding: ghost smile */
  stroke-width: 5px;
  stroke-linecap: round;
}
.bub path {
  fill: #f6f6f4; /* encoding: speech bubble */
}
.bub text {
  font-size: 21px;
}
.bub .b {
  font-size: 26px;
  font-weight: 700;
}
</style>
