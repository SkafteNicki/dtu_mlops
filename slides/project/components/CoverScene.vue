<!-- Cover: a huge machine around a tiny model. An avocado goes in, avocado toast comes out. -->
<template>
  <svg class="cover-scene" viewBox="0 0 520 436" role="img" aria-label="A huge machine with panels for data, tests, API and monitoring. In a small round window in the middle sits a tiny robot that says: I think it is ripe. An avocado goes in on the left and avocado toast comes out on the right.">
    <!-- chimney -->
    <path class="metal" d="M386,62 H430 V128 H386 Z" />
    <path class="smoke" d="M404,50 q-14,-14 2,-24 M420,46 q14,-14 -2,-28" />
    <!-- funnel -->
    <path class="metal" d="M66,66 H176 L146,128 H96 Z" />
    <!-- body -->
    <rect class="body" x="44" y="126" width="432" height="246" rx="16" />
    <g class="rivets"><circle v-for="[x, y] in [[62, 144], [458, 144], [62, 354], [458, 354]]" :key="`${x}${y}`" :cx="x" :cy="y" r="5" /></g>
    <!-- panels -->
    <g v-for="p in [{ t: 'DATA', x: 78, y: 160 }, { t: 'TESTS', x: 78, y: 262 }, { t: 'API', x: 346, y: 160 }, { t: 'ALARMS', x: 346, y: 262 }]" :key="p.t" :transform="`translate(${p.x} ${p.y})`">
      <rect class="panel" width="98" height="80" rx="6" />
      <text class="label" x="49" y="64">{{ p.t }}</text>
    </g>
    <path class="draw" d="M100,176 h54 M100,188 h54 M100,200 h34" />
    <path class="ok" d="M98,292 l8,8 14,-16 M132,292 l8,8 14,-16" />
    <path class="draw" d="M366,188 h20 M404,188 h20 M386,178 v20 M404,178 v20" />
    <path class="draw" d="M368,302 a27,27 0 0 1 54,0" /><path class="needle" d="M395,302 L412,286" />
    <!-- window with the model -->
    <path class="pipe" d="M176,200 H200 M176,302 H200 M320,200 H346 M320,302 H346" />
    <circle class="window" cx="260" cy="250" r="66" />
    <g transform="translate(205 186) scale(0.52)"><Robot bare mood="happy" arms="shrug" /></g>
    <!-- belt -->
    <rect class="belt" x="0" y="404" width="520" height="26" rx="13" />
    <circle v-for="x in 11" :key="x" class="wheel" :cx="13 + (x - 1) * 49.4" cy="417" r="7" />
    <path class="metal" d="M70,372 v32 h-22 v-32 z M472,372 v32 h-22 v-32 z" />
    <path class="chute" d="M200,372 H320 V404 H200 Z" />
    <g transform="translate(10 -4) scale(0.52)"><Avocado /></g>
    <g transform="translate(92 6) scale(0.52)"><Avocado /></g>
    <g transform="translate(340 352) scale(0.42)"><path class="crust" d="M0,40 Q-10,8 24,6 H98 Q132,8 122,40 V124 H0 Z" /></g>
    <g class="toast" transform="translate(398 342)"><path class="crust" d="M2,18 Q-4,2 14,0 H62 Q80,2 74,18 V66 H2 Z" /><path class="spread" d="M10,20 Q8,8 20,8 H56 Q68,8 66,20 V58 H10 Z" /><circle class="pepper" v-for="[x, y] in [[24, 22], [42, 18], [54, 32], [22, 42], [40, 46]]" :key="x" :cx="x" :cy="y" r="2.5" /></g>
    <!-- speech -->
    <g class="bubble">
      <path d="M196,16 H366 Q380,16 380,30 V60 Q380,74 366,74 H292 L268,176 L262,74 H196 Q182,74 182,60 V30 Q182,16 196,16 Z" />
      <text x="281" y="46">I think it's ripe.</text>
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
.body {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 4px;
}
.metal,
.chute {
  fill: var(--robot-metal);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.chute {
  fill: var(--robot-edge);
}
.rivets circle,
.wheel {
  fill: var(--outline);
}
.panel {
  fill: var(--paper);
  stroke: var(--outline);
  stroke-width: 2px;
}
.label {
  fill: var(--ink);
  font-size: 18px;
  font-weight: 700;
}
.draw,
.pipe,
.smoke {
  fill: none;
  stroke: var(--muted);
  stroke-width: 4px;
  stroke-linecap: round;
}
.pipe {
  stroke: var(--outline);
  stroke-width: 12px;
  stroke-linecap: butt;
}
.ok {
  fill: none;
  stroke: #5f9e3a; /* encoding: a passing test */
  stroke-width: 5px;
  stroke-linecap: round;
}
.needle {
  stroke: var(--accent);
  stroke-width: 5px;
  stroke-linecap: round;
}
.window {
  fill: var(--paper);
  stroke: var(--accent);
  stroke-width: 5px;
}
.belt {
  fill: var(--line);
  stroke: var(--outline);
  stroke-width: 3px;
}
.crust {
  fill: #a9713f; /* encoding: toast */
}
.spread {
  fill: #b9cf6a; /* encoding: mashed avocado */
}
.pepper {
  fill: #35302e; /* encoding: pepper */
}
.bubble path {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.bubble text {
  fill: var(--ink);
  font-size: 24px;
  font-weight: 600;
}
</style>
