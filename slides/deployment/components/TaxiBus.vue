<!-- Latency and throughput: a taxi and a bus. -->
<template>
  <svg viewBox="0 0 877 158" role="img" aria-label="A taxi with one passenger, and a bus with many">
    <g transform="translate(40 40)">
      <path class="taxi" d="M0,72 V52 q0,-10 12,-12 L46,34 L72,6 q5,-6 14,-6 h58 q9,0 14,7 l18,27 l26,6 q12,3 12,14 V72 z" />
      <path class="glass" d="M58,34 L80,10 H112 V34 Z M122,34 V10 H144 L162,34 Z" />
      <rect class="sign" x="92" y="-20" width="46" height="18" rx="4" />
      <text class="tx" x="115" y="-11">TAXI</text>
      <circle class="head" cx="96" cy="22" r="8" />
      <circle v-for="x in [48, 168]" :key="x" class="wheel" :cx="x" cy="74" r="17" />
    </g>
    <g transform="translate(486 18)">
      <rect class="bus" width="330" height="96" rx="14" />
      <g v-for="i in 7" :key="i" :transform="`translate(${14 + (i - 1) * 39} 16)`"><rect class="glass" width="33" height="34" rx="4" /><circle class="head" cx="16" cy="20" r="8.5" /><path class="head" d="M5,34 a11,9 0 0 1 22,0 z" /></g>
      <rect class="glass" x="290" y="16" width="32" height="66" rx="4" />
      <text class="ln" x="146" y="70">leaves when full, or after a while</text>
      <circle v-for="x in [62, 262]" :key="x" class="wheel" :cx="x" cy="98" r="18" />
    </g>
    <path class="road" d="M0,134 H877" />
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 84%;
  margin: 0 auto;
}
.taxi {
  fill: #e0b13a; /* encoding: a yellow taxi */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.bus {
  fill: var(--robot);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.glass {
  fill: #dfe9ef; /* encoding: car windows */
}
.head {
  fill: #1d1a1b; /* encoding: passengers */
}
.sign {
  fill: #ffffff; /* encoding: the taxi sign */
  stroke: var(--robot-edge);
  stroke-width: 2px;
}
.wheel {
  fill: #2a2627; /* encoding: tyres */
  stroke: var(--robot-metal);
  stroke-width: 5px;
}
.road {
  stroke: var(--outline);
  stroke-width: 3px;
}
text {
  font-family: var(--font-sans);
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: central;
}
.tx {
  fill: #1d1a1b; /* encoding: the taxi sign */
  font-size: 17px;
}
.ln {
  fill: #ffffff; /* encoding: paint on the bus */
  font-size: 18px;
}
</style>
