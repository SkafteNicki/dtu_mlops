<!-- A drawn hand in a 100 x 130 box. kind: rock | paper | scissors. `bare` gives a <g> for use inside another <svg>. -->
<script setup lang="ts">
defineProps<{ kind: string; bare?: boolean }>()
</script>

<template>
  <component :is="bare ? 'g' : 'svg'" class="hand" v-bind="bare ? {} : { viewBox: '-4 -4 108 138', role: 'img', 'aria-label': kind }">
    <path class="sleeve" d="M30,112 H70 V130 H30 Z" />
    <g v-if="kind === 'paper'">
      <rect x="14" y="52" width="16" height="54" rx="8" transform="rotate(-42 24 98)" />
      <rect v-for="(f, i) in [[20, 20], [35, 6], [50, 9], [65, 24]]" :key="i" :x="f[0]" :y="f[1]" width="15" :height="78 - f[1]" rx="7.5" />
      <path class="palm" d="M20,60 V100 Q20,116 36,116 H64 Q80,116 80,100 V60" />
      <path class="crease" d="M35,60 V72 M50,60 V72 M65,60 V72" />
    </g>
    <g v-else-if="kind === 'scissors'">
      <rect x="28" y="4" width="16" height="72" rx="8" transform="rotate(-13 36 76)" />
      <rect x="46" y="2" width="16" height="74" rx="8" transform="rotate(13 54 76)" />
      <rect x="20" y="58" width="60" height="58" rx="17" />
      <rect x="50" y="60" width="15" height="30" rx="7.5" />
      <rect x="65" y="63" width="15" height="28" rx="7.5" />
      <rect x="20" y="80" width="42" height="16" rx="8" />
    </g>
    <g v-else>
      <rect x="18" y="50" width="64" height="66" rx="18" />
      <rect v-for="x in [18, 34, 50, 66]" :key="x" :x="x" y="46" width="16" height="36" rx="8" />
      <rect x="16" y="76" width="46" height="17" rx="8.5" />
    </g>
  </component>
</template>

<style scoped>
.hand {
  overflow: visible;
}
rect,
.sleeve {
  fill: var(--robot-metal);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.sleeve {
  fill: var(--accent);
}
.palm {
  fill: var(--robot-metal);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.crease {
  fill: none;
  stroke: var(--robot-edge);
  stroke-width: 3px;
  stroke-linecap: round;
}
</style>
