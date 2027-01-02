<!-- Cover: the model works the door of club main. A pull request with no tests is not on the list. -->
<template>
  <svg class="cover-scene" viewBox="0 0 520 480" role="img" aria-label="A stern robot bouncer guards the door of a club called main. A small robot with a file named quick_fix.py wants to get in. The bouncer says: no tests, no entry.">
    <!-- wall and door -->
    <rect class="wall" x="6" y="96" width="300" height="352" rx="6" />
    <g class="bricks"><path d="M6,150 H60 M6,206 H60 M6,262 H60 M6,318 H60 M6,374 H60 M252,150 H306 M252,206 H306 M252,262 H306 M252,318 H306 M252,374 H306" /></g>
    <rect class="glow" x="64" y="178" width="184" height="270" />
    <rect class="door" x="64" y="178" width="92" height="270" />
    <rect class="door" x="156" y="178" width="92" height="270" />
    <!-- neon sign -->
    <rect class="sign" x="66" y="112" width="180" height="54" rx="10" />
    <text class="neon" x="156" y="140">main</text>
    <!-- the bouncer -->
    <g transform="translate(60 196) scale(1.02)">
      <Robot bare mood="angry" arms="hips" />
      <path class="shades" d="M66,66 H94 Q96,88 80,88 Q66,88 66,66 Z M106,66 H134 Q134,88 120,88 Q104,88 106,66 Z M92,69 H108" />
      <rect class="badge" x="70" y="151" width="60" height="26" rx="4" />
      <text class="ci" x="100" y="165">CI</text>
    </g>
    <!-- rope -->
    <g class="post"><path d="M292,350 V444 M280,446 H304" /><circle cx="292" cy="346" r="9" /></g>
    <g class="post"><path d="M512,350 V444 M500,446 H524" /><circle cx="512" cy="346" r="9" /></g>
    <!-- the guest -->
    <g transform="translate(330 244) scale(0.8)"><Robot bare mood="worried" arms="shrug" /></g>
    <path class="rope" d="M292,356 Q402,440 512,356" />
    <g transform="rotate(-5 412 226)">
      <path class="paper" d="M340,198 H462 L484,220 V254 H340 Z" />
      <path class="fold" d="M462,198 V220 H484" />
      <text class="mono" x="411" y="230">quick_fix.py</text>
    </g>
    <path class="floor" d="M0,448 H520" />
    <!-- speech -->
    <g class="bubble">
      <path d="M262,18 H500 Q514,18 514,32 V92 Q514,106 500,106 H300 L236,190 L262,106 Q248,106 248,92 V32 Q248,18 262,18 Z" />
      <text x="381" y="46">No tests,</text>
      <text x="381" y="78">no entry.</text>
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
.wall {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 3px;
}
.bricks path {
  stroke: var(--line);
  stroke-width: 3px;
}
.door {
  fill: #2c2a35; /* encoding: a dark club door */
  stroke: var(--robot-edge);
  stroke-width: 4px;
}
.sign {
  fill: #1d1a1b; /* encoding: neon sign backing */
  stroke: var(--accent);
  stroke-width: 3px;
}
.neon {
  fill: #ff8a90; /* encoding: neon light */
  font-family: var(--font-mono);
  font-size: 34px;
  font-weight: 700;
}
.shades {
  fill: #0c0a0b; /* encoding: sunglasses */
  stroke: #ffffff; /* encoding: sunglasses */
  stroke-width: 3px;
}
.badge {
  fill: #ffffff; /* encoding: name badge */
}
.ci {
  fill: #1a1718; /* encoding: name badge */
  font-size: 19px;
  font-weight: 700;
}
.post path {
  stroke: #c9a24a; /* encoding: brass */
  stroke-width: 8px;
  stroke-linecap: round;
}
.post circle {
  fill: #c9a24a; /* encoding: brass */
}
.rope {
  fill: none;
  stroke: var(--accent);
  stroke-width: 11px;
  stroke-linecap: round;
}
.paper {
  fill: #f3f1f0; /* encoding: paper */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.fold {
  fill: none;
  stroke: #a8a09c; /* encoding: paper */
  stroke-width: 3px;
}
.mono {
  fill: #1a1718; /* encoding: ink on paper */
  font-family: var(--font-mono);
  font-size: 17px;
  font-weight: 700;
}
.floor {
  stroke: var(--outline);
  stroke-width: 4px;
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
  font-weight: 700;
}
</style>
