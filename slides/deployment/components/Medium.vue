<!-- A probability of 0.82 behind a label that says "Medium". -->
<template>
  <svg viewBox="0 0 877 186" role="img" aria-label="The dashboard calls everything from 40 to 85 percent medium. The model said 82 percent.">
    <text class="t" x="0" y="14">What the model said</text>
    <g transform="translate(0 78)">
      <rect class="zone" width="350" height="50" x="0" />
      <rect class="zone mid" width="394.6" height="50" x="350.8" />
      <rect class="zone" width="131" height="50" x="746" />
      <text x="175" y="25">Low</text><text class="on" x="520" y="25">Medium</text><text x="811" y="25">High</text>
      <text class="tick" x="8" y="74">0%</text><text class="tick" x="350" y="74">40%</text><text class="tick" x="746" y="74">85%</text><text class="tick" x="858" y="74">100%</text>
      <path class="pin" d="M719,-6 V58" />
      <path class="tip" d="M709,-18 h20 l-10,14 z" />
      <text class="val" x="719" y="-34">82% late</text>
    </g>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
  overflow: visible;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 23px;
  font-weight: 600;
  text-anchor: middle;
  dominant-baseline: central;
}
.t {
  fill: var(--muted);
  font-weight: 400;
  text-anchor: start;
}
.zone {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.mid {
  fill: var(--outline);
}
.on {
  fill: var(--paper);
}
.tick {
  fill: var(--muted);
  font-size: 18px;
  font-weight: 400;
}
.pin {
  stroke: var(--accent);
  stroke-width: 5px;
}
.tip,
.val {
  fill: var(--accent);
}
.val {
  font-size: 30px;
  font-weight: 700;
}
</style>
