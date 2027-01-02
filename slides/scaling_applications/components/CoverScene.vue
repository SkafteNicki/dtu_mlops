<!-- Cover: a race car called GPU, stuck behind a tractor called DataLoader. -->
<template>
  <svg
    class="cover-scene"
    viewBox="0 40 560 400"
    role="img"
    aria-label="An angry robot in a race car called GPU is stuck behind a slow tractor. The tractor pulls a wagon called DataLoader with photos of hands. Its driver is asleep."
  >
    <circle class="sun" cx="78" cy="78" r="30" />
    <path class="hill" d="M0,330 Q90,232 210,300 Q330,210 450,290 Q510,262 560,286 V352 H0 Z" />
    <g class="sign" transform="translate(246 246)">
      <path class="pole" d="M0,0 V120" />
      <circle r="34" /><text y="2">30</text>
    </g>
    <path class="road" d="M0,350 H560 V432 H0 Z" />
    <path class="stripe" d="M0,416 H560" />
    <g transform="translate(-6 392) scale(0.88)"><Car /></g>
    <g transform="translate(262 384) scale(0.92)"><Tractor /></g>
    <g class="bubble">
      <path d="M150,96 H300 Q316,96 316,112 V146 Q316,162 300,162 H190 L150,204 L158,162 H150 Q134,162 134,146 V112 Q134,96 150,96 Z" />
      <text x="225" y="130">COME ON!</text>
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
.sun {
  fill: #e0b13a; /* encoding: the sun */
}
.hill {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 3px;
}
.road {
  fill: #4a4546; /* encoding: asphalt */
}
.stripe {
  stroke: #ffffff; /* encoding: road paint */
  stroke-width: 5px;
  stroke-dasharray: 46 30;
}
.pole {
  stroke: var(--robot-metal);
  stroke-width: 7px;
}
.sign circle {
  fill: #ffffff; /* encoding: a road sign */
  stroke: #c92f39; /* encoding: a road sign */
  stroke-width: 9px;
}
.sign text {
  fill: #1a1718; /* encoding: a road sign */
  font-size: 32px;
  font-weight: 700;
}
.bubble path {
  fill: var(--paper);
  stroke: var(--accent);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.bubble text {
  fill: var(--accent);
  font-size: 30px;
  font-weight: 700;
}
</style>
