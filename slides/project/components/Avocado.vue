<!-- An avocado in a 100 x 130 box, for inside an <svg>. kind: whole | half | rotten -->
<script setup lang="ts">
withDefaults(defineProps<{ kind?: string }>(), { kind: 'whole' })
</script>

<template>
  <g class="avo" :class="kind">
    <path class="skin" d="M50,4 C70,4 74,26 80,48 C88,70 96,78 94,96 C92,118 72,128 50,128 C28,128 8,118 6,96 C4,78 12,70 20,48 C26,26 30,4 50,4 Z" />
    <g v-if="kind === 'half'">
      <path class="flesh" d="M50,14 C64,14 66,32 72,52 C78,72 85,80 84,95 C82,111 67,118 50,118 C33,118 18,111 16,95 C15,80 22,72 28,52 C34,32 36,14 50,14 Z" />
      <circle class="pit" cx="50" cy="86" r="20" />
    </g>
    <path v-else class="shine" d="M28,62 Q32,40 40,26" />
    <g v-if="kind === 'rotten'">
      <circle class="mould" cx="60" cy="50" r="10" /><circle class="mould" cx="36" cy="92" r="14" /><circle class="mould" cx="70" cy="98" r="8" />
      <path class="smell" d="M22,-8 q-8,-9 0,-18 t0,-18 M50,-14 q-8,-9 0,-18 t0,-18 M78,-8 q-8,-9 0,-18 t0,-18" />
    </g>
    <rect class="stem" x="45" y="-2" width="10" height="9" rx="2" />
  </g>
</template>

<style scoped>
.skin {
  fill: #5f9e3a; /* encoding: green avocado skin */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.half .skin {
  fill: #2f4a26; /* encoding: ripe avocado skin */
}
.flesh {
  fill: #d9e08a; /* encoding: avocado flesh */
}
.pit {
  fill: #8a5a33; /* encoding: avocado pit */
}
.stem {
  fill: #8a5a33; /* encoding: stem */
}
.shine {
  fill: none;
  stroke: #a5d47c; /* encoding: shine on the skin */
  stroke-width: 5px;
  stroke-linecap: round;
}
.mould {
  fill: #d8dcd2; /* encoding: mould */
}
.smell {
  fill: none;
  stroke: var(--muted);
  stroke-width: 3px;
  stroke-linecap: round;
}
</style>
