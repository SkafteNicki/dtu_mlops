<!-- Hygge, the engineering edition: blanket, candles, hot drink, and every test is green. -->
<template>
  <svg class="hygge" viewBox="-34 0 476 390" role="img" aria-label="The robot sits in an armchair under a blanket, with a mug, candles and a laptop where all checks have passed">
    <circle class="glow" cx="120" cy="170" r="150" />
    <!-- lamp -->
    <path class="pole" d="M60,372 V120 M34,372 H86" />
    <path class="shade" d="M30,122 L46,66 H78 L92,122 Z" />
    <!-- chair -->
    <path class="chair" d="M116,140 Q116,78 180,78 H262 Q326,78 326,140 V356 H116 Z" />
    <g transform="translate(116 76) scale(1.06)"><Robot bare mood="happy" /></g>
    <!-- blanket -->
    <path class="blanket" d="M134,262 Q220,236 308,262 L322,366 H120 Z" />
    <path class="check" d="M130,296 H314 M126,330 H318 M172,252 L164,366 M222,247 V366 M272,252 L280,366" />
    <path class="arm" d="M96,236 Q96,214 118,214 Q140,214 140,236 V366 H96 Z M302,236 Q302,214 324,214 Q346,214 346,236 V366 H302 Z" />
    <!-- laptop on the lap -->
    <g>
      <rect class="screen" x="150" y="216" width="142" height="86" rx="6" />
      <text class="ok" x="221" y="245">✓ all checks</text>
      <text class="ok" x="221" y="270">have passed</text>
      <path class="base" d="M138,302 H304 L312,314 H130 Z" />
    </g>
    <!-- table, mug, candles -->
    <path class="pole" d="M400,372 V300 M376,372 H424" />
    <rect class="table" x="358" y="292" width="82" height="11" rx="3" />
    <path class="mug" d="M368,262 H396 V292 H368 Z M396,268 q13,0 13,9 q0,9 -13,9" />
    <path class="steam" d="M376,252 q-6,-9 0,-17 q6,-8 0,-16 M389,252 q-6,-9 0,-17 q6,-8 0,-16" />
    <rect class="wax" x="418" y="262" width="13" height="30" />
    <path class="flame" d="M424.500,258 q-9,-9 0,-22 q9,13 0,22 z" />
    <path class="floor" d="M0,374 H440" />
  </svg>
</template>

<style scoped>
.hygge {
  display: block;
  width: 100%;
}
.glow {
  fill: var(--accent);
  opacity: 0.08;
}
.pole,
.floor {
  fill: none;
  stroke: var(--outline);
  stroke-width: 6px;
  stroke-linecap: round;
}
.floor {
  stroke-width: 3px;
}
.shade,
.wax,
.mug {
  fill: var(--ink);
}
.mug {
  stroke: var(--ink);
  stroke-width: 4px;
}
.chair {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 4px;
}
.arm {
  fill: var(--line);
  stroke: var(--outline);
  stroke-width: 4px;
}
.blanket {
  fill: var(--accent);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.check {
  fill: none;
  stroke: var(--on-accent);
  stroke-width: 3px;
  opacity: 0.45;
}
.screen {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 4px;
}
.base,
.table {
  fill: var(--ink);
}
.ok {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  font-weight: 600;
  text-anchor: middle;
}
.steam {
  fill: none;
  stroke: var(--muted);
  stroke-width: 3px;
  stroke-linecap: round;
}
.flame {
  fill: var(--accent);
}
</style>
