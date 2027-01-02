<!-- An API explained by a Danish wall socket: the toaster only knows the front, the power plant can change behind it. -->
<template>
  <svg viewBox="0 0 877 318" role="img" aria-label="A toaster plugged into a Danish wall socket, which looks like a smiling face. Behind the wall: wind, sun or a power plant. The toaster can't tell.">
    <!-- toaster -->
    <g transform="translate(12 118)">
      <path class="toast" d="M40,10 q0,-52 34,-52 h32 q34,0 34,52 z" />
      <rect class="toaster" x="0" y="0" width="190" height="112" rx="24" />
      <path class="slot" d="M30,18 H150" />
      <rect class="lever" x="164" y="38" width="34" height="13" rx="6" />
      <path class="foot" d="M26,114 h28 M136,114 h28" />
      <text class="lab" x="95" y="70">client</text>
    </g>
    <path class="cord" d="M204,206 C260,268 268,160 318,160" />
    <rect class="plug" x="306" y="139" width="46" height="42" rx="9" />
    <!-- wall -->
    <rect class="wall" x="500" y="0" width="26" height="318" />
    <!-- the Danish socket: two round holes and a half-moon for the earth pin -->
    <g transform="translate(424 160)">
      <rect class="plate" x="-64" y="-64" width="128" height="128" rx="14" />
      <circle class="ring" r="50" />
      <circle class="hole" cx="-20" cy="-9" r="8.5" />
      <circle class="hole" cx="20" cy="-9" r="8.5" />
      <path class="hole" d="M-18,15 H18 A18,18 0 0 1 -18,15 Z" />
    </g>
    <text class="cap api" x="424" y="258">API</text>
    <text class="cap" x="424" y="288">230 V</text>
    <!-- behind the wall -->
    <g class="src" transform="translate(556 0)">
      <g transform="translate(46 50)">
        <path class="mast" d="M0,0 V48" />
        <path v-for="a in [0, 120, 240]" :key="a" class="blade" :transform="`rotate(${a})`" d="M0,0 L5,-15 L0,-44 L-5,-15 z" />
      </g>
      <text x="116" y="54">model v1</text>
      <g transform="translate(46 160)">
        <circle class="sun" r="20" />
        <path v-for="a in 8" :key="a" class="ray" :transform="`rotate(${a * 45})`" d="M0,-28 V-40" />
      </g>
      <text x="116" y="160">model v2</text>
      <g transform="translate(8 228)">
        <path class="plant" d="M0,62 L10,8 H32 L38,62 Z M44,62 V28 H76 V62 Z" />
        <path class="steam" d="M14,2 q-8,-10 2,-18 M27,2 q-8,-10 2,-18" />
      </g>
      <text x="116" y="266">v3, scikit-learn</text>
    </g>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 24px;
  dominant-baseline: central;
}
.lab,
.cap {
  text-anchor: middle;
}
.lab {
  font-size: 26px;
  font-weight: 700;
}
.cap {
  font-size: 22px;
}
.api {
  fill: var(--accent);
  font-size: 30px;
  font-weight: 700;
}
.toast {
  fill: #d9a35c; /* encoding: toast */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.toaster {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 3px;
}
.slot,
.foot {
  stroke: var(--ink);
  stroke-width: 7px;
  stroke-linecap: round;
}
.lever {
  fill: var(--ink);
}
.cord {
  fill: none;
  stroke: var(--ink);
  stroke-width: 7px;
  stroke-linecap: round;
}
.plug {
  fill: var(--ink);
}
.wall {
  fill: var(--outline);
}
.plate {
  fill: #f6f3f1; /* encoding: a white wall socket */
  stroke: var(--accent);
  stroke-width: 5px;
}
.ring {
  fill: #e3dedb; /* encoding: a white wall socket */
}
.hole {
  fill: #1d1a1b; /* encoding: the holes of the socket */
}
.mast {
  stroke: var(--muted);
  stroke-width: 6px;
}
.blade {
  fill: var(--ink);
}
.sun {
  fill: var(--ink);
}
.ray {
  stroke: var(--ink);
  stroke-width: 5px;
  stroke-linecap: round;
}
.plant {
  fill: var(--ink);
}
.steam {
  fill: none;
  stroke: var(--muted);
  stroke-width: 4px;
  stroke-linecap: round;
}
</style>
