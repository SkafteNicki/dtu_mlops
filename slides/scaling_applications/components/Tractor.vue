<!-- The tractor with a wagon full of photos, as a <g>: ground at y = 0, about 300 wide, driving to the right. -->
<script setup lang="ts">
import rock from '../images/rock.jpg'
import paper from '../images/paper.jpg'
import scissors from '../images/scissors.jpg'

withDefaults(defineProps<{ label?: string }>(), { label: 'DataLoader' })
const PILE = [
  [rock, 8, -118, -5],
  [paper, 52, -120, 4],
  [scissors, 94, -117, -3],
  [scissors, 30, -154, 7],
  [rock, 76, -153, -6],
] as const
</script>

<template>
  <g class="tractor">
    <image v-for="([src, x, y, a], i) in PILE" :key="i" :href="src" :x="x" :y="y" width="38" height="38" :transform="`rotate(${a} ${x + 19} ${y + 19})`" />
    <path class="wood" d="M0,-82 H142 V-34 H0 Z" />
    <path class="hitch" d="M142,-42 H176" />
    <text data-visual-prop="label" x="71" y="-57">{{ label }}</text>
    <g v-for="x in [32, 112]" :key="x"><circle class="tyre" :cx="x" cy="-20" r="20" /><circle class="rim" :cx="x" cy="-20" r="8" /></g>
    <g transform="translate(160 0)">
      <text v-for="(c, i) in [[128, -152, 24], [142, -176, 32], [126, -208, 42]]" :key="i" class="snore" :x="c[0]" :y="c[1]" :style="{ fontSize: `${c[2]}px` }">z</text>
      <path class="pipe" d="M122,-90 V-134" />
      <path class="cab" d="M20,-154 H82 L88,-84 H12 Z" />
      <path class="glass" d="M28,-146 H76 L80,-90 H22 Z" />
      <g transform="translate(18 -148) scale(0.33)"><Robot bare mood="asleep" /></g>
      <path class="green" d="M10,-88 H140 Q150,-88 150,-74 V-36 H10 Z" />
      <path class="grill" d="M140,-78 V-48" />
      <circle class="tyre" cx="44" cy="-42" r="42" /><circle class="hub" cx="44" cy="-42" r="19" />
      <circle class="tyre" cx="126" cy="-25" r="25" /><circle class="hub" cx="126" cy="-25" r="11" />
    </g>
  </g>
</template>

<style scoped>
.wood {
  fill: #a9713f; /* encoding: wood */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.hitch,
.pipe {
  stroke: var(--robot-metal);
  stroke-width: 7px;
}
.cab,
.green {
  fill: #4c8a52; /* encoding: a green tractor */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.glass {
  fill: #dfe9ef; /* encoding: a window */
}
.grill {
  stroke: var(--robot-edge);
  stroke-width: 5px;
}
.tyre {
  fill: #2a2627; /* encoding: tyres */
  stroke: var(--robot-metal);
  stroke-width: 4px;
}
.rim {
  fill: var(--robot-metal);
}
.hub {
  fill: #e0b13a; /* encoding: a tractor wheel */
}
text {
  fill: #ffffff; /* encoding: paint on wood */
  font-family: var(--font-sans);
  font-size: 23px;
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: central;
}
.snore {
  fill: var(--ink);
}
.tractor :deep(.zzz) {
  display: none;
}
</style>
