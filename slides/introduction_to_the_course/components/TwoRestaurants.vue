<!-- Exploration vs. exploitation: the robot in front of the place it knows and the place that just opened. -->
<template>
  <svg class="two" viewBox="0 0 875 262" role="img" aria-label="A robot stands between a plain restaurant called The Core and a shiny new one with a grand opening">
    <path class="ground" d="M0,254 H875" />
    <!-- the usual -->
    <g transform="translate(20 0)">
      <rect class="wall" x="0" y="66" width="270" height="188" />
      <path class="roof" d="M-10,66 H280 L262,36 H8 Z" />
      <rect class="sign" x="52" y="10" width="166" height="44" rx="5" />
      <text class="name" x="135" y="33">The Core</text>
      <rect class="win" x="24" y="98" width="92" height="66" />
      <text class="menu" x="70" y="122">same menu</text>
      <text class="menu" x="70" y="144">as last year</text>
      <rect class="door" x="164" y="128" width="72" height="126" />
      <circle class="knob" cx="224" cy="194" r="4" />
      <text class="menu" x="70" y="196">★★★★</text>
    </g>
    <!-- grand opening -->
    <g transform="translate(570 0)">
      <rect class="wall" x="0" y="66" width="286" height="188" />
      <path class="awning" d="M-10,66 H296 V88 q-17,18 -34,0 q-17,18 -34,0 q-17,18 -34,0 q-17,18 -34,0 q-17,18 -34,0 q-17,18 -34,0 q-17,18 -34,0 q-17,18 -34,0 q-17,18 -34,0 Z" />
      <rect class="sign hot" x="26" y="10" width="234" height="46" rx="5" />
      <text class="name on" x="143" y="34">GRAND OPENING!</text>
      <rect class="door" x="40" y="128" width="72" height="126" />
      <circle class="knob" cx="52" cy="194" r="4" />
      <rect class="win" x="148" y="112" width="112" height="66" />
      <text class="menu" x="204" y="136">try our new</text>
      <text class="menu" x="204" y="158">agents</text>
      <text class="menu" x="204" y="208">no reviews yet</text>
    </g>
    <g transform="translate(334 28) scale(0.9)"><Robot bare mood="worried" arms="shrug" /></g>
    <text class="q" x="322" y="110">?</text>
    <text class="q" x="536" y="110">?</text>
  </svg>
</template>

<style scoped>
.two {
  display: block;
  width: 100%;
  overflow: visible;
}
.ground {
  stroke: var(--ink);
  stroke-width: 4px;
}
.wall,
.win,
.sign {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 3px;
}
.win,
.sign {
  fill: var(--paper);
}
.roof {
  fill: var(--outline);
}
.door {
  fill: var(--line);
  stroke: var(--outline);
  stroke-width: 3px;
}
.knob {
  fill: var(--ink);
}
.awning,
.sign.hot {
  fill: var(--accent);
  stroke: var(--robot-edge);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.name {
  font-size: 26px;
  font-weight: 700;
}
.name.on {
  fill: var(--on-accent);
}
.menu {
  fill: var(--muted);
  font-size: 17px;
}
.q {
  fill: var(--accent);
  font-size: 52px;
  font-weight: 700;
}
</style>
