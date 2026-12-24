<!-- Seconds per epoch for 0 to 8 workers. `hide` keeps all but the first bar back until the room has guessed. -->
<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(defineProps<{ values: number[]; hide?: boolean; best?: number; unit?: string }>(), { hide: false, best: -1, unit: 's' })
const W = [0, 1, 2, 4, 8]
const top = computed(() => Math.max(...props.values))
const H = 214
</script>

<template>
  <svg class="bars" viewBox="0 0 540 322" role="img" :aria-label="`Seconds per epoch with 0, 1, 2, 4 and 8 workers: ${hide ? 'hidden' : values.join(', ')}`">
    <g v-for="(v, i) in values" :key="i" :transform="`translate(${22 + i * 104} 0)`">
      <g v-if="!hide || i === 0">
        <rect :class="{ hl: i === best }" x="0" :y="254 - (v / top) * H" width="80" :height="(v / top) * H" />
        <text class="v" :class="{ on: i === best }" x="40" :y="254 - (v / top) * H - 18">{{ v.toFixed(1) }} {{ unit }}</text>
      </g>
      <text v-else class="v" x="40" y="222">?</text>
      <text class="n" x="40" y="276">{{ W[i] }}</text>
    </g>
    <path class="axis" d="M8,254 H532" />
    <text class="t" x="270" y="308">num_workers</text>
  </svg>
</template>

<style scoped>
.bars {
  display: block;
  width: 100%;
}
rect {
  fill: var(--outline);
}
.hl {
  fill: var(--accent);
}
.axis {
  stroke: var(--ink);
  stroke-width: 2px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.v {
  font-size: 27px;
  font-weight: 700;
}
.on {
  fill: var(--accent);
}
.n {
  font-size: 24px;
}
.t {
  fill: var(--muted);
  font-family: var(--font-mono);
  font-size: 20px;
}
</style>
