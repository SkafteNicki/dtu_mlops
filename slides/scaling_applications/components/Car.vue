<!-- The race car with the robot in it, as a <g>: ground at y = 0, about 275 wide, driving to the right. -->
<script setup lang="ts">
withDefaults(defineProps<{ mood?: string; arms?: string; rocket?: boolean }>(), { mood: 'angry', arms: 'up', rocket: false })
</script>

<template>
  <g class="car">
    <g v-if="rocket">
      <path class="flame" d="M2,-62 q-40,6 -62,20 q34,0 34,6 q-20,4 -24,12 q36,4 52,-10 z" />
      <path class="core" d="M2,-56 q-22,6 -34,14 q22,6 34,2 z" />
    </g>
    <g transform="translate(74 -166) scale(0.63)"><Robot bare :mood="mood" :arms="arms" /></g>
    <path class="dark" d="M0,-106 H40 V-88 H0 Z M14,-88 H26 V-56 H14 Z" />
    <path class="body" d="M4,-62 H74 Q82,-88 100,-90 L106,-66 L156,-66 L262,-38 Q274,-34 274,-18 H4 Z" />
    <path class="dark" d="M232,-22 H286 V-10 H232 Z" />
    <text x="146" y="-41">GPU</text>
    <g v-for="[x, r] in [[48, 31], [222, 27]]" :key="x">
      <circle class="tyre" :cx="x" :cy="-r" :r="r" /><circle class="rim" :cx="x" :cy="-r" :r="r * 0.45" />
    </g>
  </g>
</template>

<style scoped>
.body {
  fill: var(--robot);
  stroke: var(--robot-edge);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.dark {
  fill: #3a3536; /* encoding: carbon wings */
  stroke: var(--robot-metal);
  stroke-width: 2px;
}
.tyre {
  fill: #2a2627; /* encoding: tyres */
  stroke: var(--robot-metal);
  stroke-width: 4px;
}
.rim {
  fill: var(--robot-metal);
}
.flame {
  fill: #e0862f; /* encoding: a flame */
}
.core {
  fill: #f6dc8b; /* encoding: a flame */
}
text {
  fill: #ffffff; /* encoding: paint on the car */
  font-family: var(--font-sans);
  font-size: 32px;
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: central;
}
</style>
