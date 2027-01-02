<!-- The two GTX 580s, drawn as generic graphics cards. -->
<template>
  <svg class="pc" viewBox="0 0 430 384" role="img" aria-label="Two graphics cards, 3 GB of memory each">
    <g v-for="(y, i) in [6, 212]" :key="y" :transform="`translate(0 ${y})`">
      <rect class="bracket" x="4" y="0" width="14" height="166" rx="2" />
      <rect class="card" x="18" y="8" width="404" height="128" rx="8" />
      <path class="pins" d="M70,142 H230" />
      <circle class="fan" cx="344" cy="72" r="53" />
      <g :transform="`translate(344 72) rotate(${i * 20})`">
        <path v-for="a in 8" :key="a" class="blade" d="M10,0 Q28,-15 47,-8" :transform="`rotate(${a * 45})`" />
      </g>
      <circle class="hub" cx="344" cy="72" r="12" />
      <text class="big" x="40" y="56">GTX 580</text>
      <text x="40" y="98">3 GB, made for games</text>
    </g>
  </svg>
</template>

<style scoped>
.pc {
  display: block;
  width: 100%;
}
.card {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 3px;
}
.bracket {
  fill: var(--robot-metal);
}
.pins {
  stroke: var(--robot-metal);
  stroke-width: 11px;
  stroke-dasharray: 6 4;
}
.fan {
  fill: var(--paper);
  stroke: var(--accent);
  stroke-width: 4px;
}
.blade {
  fill: none;
  stroke: var(--robot-metal);
  stroke-width: 6px;
  stroke-linecap: round;
}
.hub {
  fill: var(--accent);
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 21px;
  dominant-baseline: central;
}
.big {
  fill: var(--ink);
  font-size: 40px;
  font-weight: 700;
}
</style>
