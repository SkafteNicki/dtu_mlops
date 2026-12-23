<!-- One dot per line of code: 8,612 lines of C++ and CUDA (100 x 86 + 12), and the 12 lines next to this figure. -->
<script setup lang="ts">
const id = `dots-${Math.random().toString(36).slice(2)}`
</script>

<template>
  <svg class="dots" viewBox="0 0 304 380" role="img" aria-label="8,612 dots for the lines of 2012, 12 dots for the lines of today">
    <defs>
      <pattern :id="id" width="3" height="3" patternUnits="userSpaceOnUse"><rect class="dot" width="2" height="2" /></pattern>
    </defs>
    <text x="0" y="14"><tspan class="n">8,612 lines</tspan> in 2012</text>
    <g transform="translate(2 33)">
      <rect width="300" height="258" :fill="`url(#${id})`" />
      <rect y="258" width="36" height="3" :fill="`url(#${id})`" />
    </g>
    <text x="0" y="327" class="now"><tspan class="n">12 lines</tspan> today</text>
    <g transform="translate(2 348)"><rect v-for="i in 12" :key="i" class="hot" :x="(i - 1) * 3" width="2" height="2" /></g>
    <text class="tiny" x="50" y="350">← same scale</text>
  </svg>
</template>

<style scoped>
.dots {
  display: block;
  width: 100%;
}
.dot {
  fill: var(--robot-metal);
}
.hot {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  dominant-baseline: central;
}
.n {
  font-size: 27px;
  font-weight: 700;
}
.now .n {
  fill: var(--accent);
}
.tiny {
  fill: var(--muted);
  font-size: 17px;
}
</style>
