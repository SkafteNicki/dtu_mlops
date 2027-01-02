<!-- The robot with a mask and a cape, and the projects it sneaks out to at night. -->
<template>
  <svg class="secret" viewBox="0 0 345 300" role="img" aria-label="The course robot with a mask and a cape">
    <circle class="moon" cx="200" cy="140" r="136" />
    <path class="cape" d="M146,176 C96,196 60,246 24,262 C62,264 70,284 104,276 C130,288 150,276 172,284 L236,276 C214,240 214,200 206,176 Z" />
    <g transform="translate(88 32) scale(1.04)">
      <Robot bare mood="smug" arms="hips" />
      <path class="mask" fill-rule="evenodd" d="M50,62 Q100,48 150,62 L148,86 Q124,102 100,86 Q76,102 52,86 Z M69,77 a10,10 0 1 0 20,0 a10,10 0 1 0 -20,0 Z M111,77 a10,10 0 1 0 20,0 a10,10 0 1 0 -20,0 Z" />
      <path class="knot" d="M80,136 Q100,150 120,136" />
    </g>
  </svg>
</template>

<style scoped>
.secret {
  display: block;
  width: 100%;
}
.moon {
  fill: var(--surface);
  stroke: var(--line);
  stroke-width: 2px;
}
.cape {
  fill: var(--ink);
  stroke: var(--robot-edge);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.mask {
  fill: var(--ink);
}
.knot {
  fill: none;
  stroke: var(--ink);
  stroke-width: 9px;
  stroke-linecap: round;
}
</style>
