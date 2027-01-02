<!-- The model as a lemon that gets old. A drawing, not data. After the figure in the old deck. -->
<template>
  <svg class="lemons" viewBox="0 0 876 296" role="img" aria-label="Three lemons labelled model. On launch day it is fresh and worth a lot. Months later it has brown spots. A year later it is green with mould and costs money. An arrow asks: you?">
    <text class="axis" x="0" y="16">value</text>
    <path class="line" d="M24,34 V262 M24,150 H850" />
    <path class="head" d="M850,150 l-14,-8 v16 z M24,30 l-8,14 h16 z" />
    <text class="axis end" x="850" y="128">time online</text>
    <text class="sign" x="6" y="62">+</text>
    <text class="sign" x="6" y="240">–</text>
    <path class="fall" d="M190,86 C330,96 380,120 440,146 S600,222 640,234" />
    <g v-for="(l, i) in [{ x: 145, y: 82, c: 'fresh' }, { x: 440, y: 146, c: 'old' }, { x: 725, y: 236, c: 'rotten' }]" :key="i" :transform="`translate(${l.x} ${l.y}) rotate(${[-8, 4, 14][i]})`" :class="l.c">
      <path class="lemon" d="M-72,0 Q-66,-10 -54,-14 C-44,-44 40,-46 54,-15 Q66,-11 74,0 Q66,12 54,14 C42,46 -44,44 -54,14 Q-66,10 -72,0 Z" />
      <template v-if="l.c !== 'fresh'">
        <ellipse class="spot" cx="-30" cy="-18" rx="13" ry="8" />
        <ellipse class="spot" cx="36" cy="15" rx="11" ry="7" />
      </template>
      <template v-if="l.c === 'rotten'">
        <path class="mould" d="M-20,-34 q16,-10 40,-1 q28,6 26,22 q-10,10 -26,2 q-20,8 -38,-4 q-12,-10 -2,-19 z M-46,12 q12,-8 26,2 q12,12 2,18 q-20,2 -28,-20 z" />
        <path class="stink" d="M-34,-46 q7,-7 0,-14 q-7,-7 0,-14 M4,-52 q7,-7 0,-14 q-7,-7 0,-14 M42,-46 q7,-7 0,-14 q-7,-7 0,-14" />
      </template>
      <text class="name" x="0" y="1">model</text>
    </g>
    <text class="when" x="248" y="66">launch day, with cake</text>
    <g class="you">
      <text x="596" y="52">You?</text>
      <path d="M544,50 Q400,20 248,40 M566,76 Q530,96 512,114 M640,60 Q676,72 684,168" />
      <path class="tip" d="M238,42 l15,-9 l1,15 z M506,122 l4,-17 l12,11 z M685,180 l-10,-14 h18 z" />
    </g>
  </svg>
</template>

<style scoped>
.lemons {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.axis,
.when {
  fill: var(--muted);
  font-size: 20px;
}
.end {
  text-anchor: end;
}
.sign {
  font-size: 28px;
  font-weight: 700;
  text-anchor: middle;
}
.line {
  fill: none;
  stroke: var(--outline);
  stroke-width: 3px;
}
.head {
  fill: var(--outline);
}
.fall {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
  stroke-dasharray: 6 7;
}
.lemon {
  stroke: var(--robot-edge);
  stroke-width: 2px;
}
.fresh .lemon {
  fill: #ffd93b; /* encoding: a fresh lemon */
}
.old .lemon {
  fill: #cdb04a; /* encoding: an old lemon */
}
.rotten .lemon {
  fill: #8d8a4d; /* encoding: a rotten lemon */
}
.spot {
  fill: #7a5a26; /* encoding: brown spots */
}
.mould {
  fill: #6fa39a; /* encoding: mould */
}
.stink {
  fill: none;
  stroke: #6fa39a; /* encoding: mould */
  stroke-width: 3px;
}
.name {
  fill: #1a1718; /* encoding: ink on a lemon */
  font-size: 24px;
  font-weight: 700;
  text-anchor: middle;
}
.you text {
  fill: var(--accent);
  font-size: 40px;
  font-weight: 700;
  text-anchor: middle;
}
.you path {
  fill: none;
  stroke: var(--accent);
  stroke-width: 4px;
}
.you .tip {
  fill: var(--accent);
  stroke: none;
}
</style>
