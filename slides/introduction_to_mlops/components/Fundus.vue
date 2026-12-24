<!-- A drawn photo of the back of an eye, centred on (0,0) with radius 76. `bad` is an underexposed one. For use inside an <svg>. -->
<script setup lang="ts">
defineProps<{ bad?: boolean }>()
</script>

<template>
  <g>
    <circle class="retina" r="76" />
    <circle class="disc" cx="34" cy="-4" r="13" />
    <path class="vessel" d="M34,-4 C22,-38 -10,-52 -44,-44 M34,-4 C22,34 -8,50 -42,46 M34,-4 C46,-26 52,-36 58,-40 M34,-4 C46,22 52,32 56,40 M8,-42 C-6,-28 -26,-26 -40,-20 M10,38 C-4,26 -20,28 -36,20" />
    <path v-if="bad" class="dark" d="M-76,0 A76,76 0 0 1 20,-73.3 C-8,-40 6,0 -14,24 C-26,44 -20,60 -16,74.3 A76,76 0 0 1 -76,0 z" />
    <g v-if="bad" class="stamp" transform="rotate(-14)"><rect x="-82" y="-19" width="164" height="38" rx="4" /><text y="1">UNREADABLE</text></g>
  </g>
</template>

<style scoped>
.retina {
  fill: #c8622f; /* encoding: a fundus photo is orange */
}
.disc {
  fill: #f6d58c; /* encoding: optic disc */
}
.vessel {
  fill: none;
  stroke: #7d1f14; /* encoding: blood vessels */
  stroke-width: 4px;
  stroke-linecap: round;
}
.dark {
  fill: #1a0d08; /* encoding: the underexposed part of the photo */
  opacity: 0.86;
}
.stamp rect {
  fill: var(--paper);
  stroke: var(--accent);
  stroke-width: 4px;
}
.stamp text {
  fill: var(--accent);
  font-family: var(--font-sans);
  font-size: 22px;
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: central;
}
</style>
