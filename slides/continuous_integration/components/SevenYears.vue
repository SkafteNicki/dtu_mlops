<!-- The life of the Knight bug: 2003, 2005, 2012, to scale. -->
<template>
  <svg class="years" viewBox="0 0 877 290" role="img" aria-label="Timeline. 2003: the code is no longer used, but stays on the servers. 2005: somebody moves one function and does not test the old code again, which breaks it. 2012: a forgotten server runs it. The bug slept for seven years.">
    <path class="axis" d="M20,150 H857" />
    <path class="sleep" d="M209,150 H790" />
    <g v-for="(x, y) in { 2003: 40, 2005: 209, 2012: 790 }" :key="y">
      <circle :class="{ hot: y !== '2003' && y !== 2003 }" :cx="x" cy="150" r="13" />
    </g>
    <text class="y" x="40" y="190">2003</text>
    <text class="y hot" x="209" y="190">2005</text>
    <text class="y hot end" x="803" y="190">2012</text>
    <text x="20" y="222">Nobody uses</text>
    <text x="20" y="246">the code now.</text>
    <text x="20" y="270">It stays.</text>
    <text x="175" y="222">Somebody moves one function.</text>
    <text x="175" y="246">The old code is now broken,</text>
    <text x="175" y="270"><tspan class="b">and nobody runs it to check.</tspan></text>
    <text class="end" x="857" y="222">A forgotten server</text>
    <text class="end" x="857" y="246">wakes it up.</text>
    <text class="end b" x="857" y="270">$460 million.</text>
    <g transform="translate(406 -6) scale(0.56)"><Robot bare mood="asleep" /></g>
    <text class="mid" x="642" y="66">an untested change,</text>
    <text class="mid" x="642" y="94">fast asleep for 7 years</text>
  </svg>
</template>

<style scoped>
.years {
  display: block;
  width: 100%;
  overflow: visible;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  dominant-baseline: central;
}
.y {
  font-size: 26px;
  font-weight: 700;
  text-anchor: middle;
}
.end {
  text-anchor: end;
}
.b {
  font-weight: 700;
}
.mid {
  font-size: 22px;
  text-anchor: middle;
}
.axis {
  stroke: var(--outline);
  stroke-width: 4px;
}
.sleep {
  stroke: var(--accent);
  stroke-width: 7px;
}
circle {
  fill: var(--outline);
}
circle.hot,
text.hot {
  fill: var(--accent);
}
</style>
