<!-- Half a second of the Day 1 training script: who works when? Real trace. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
// src: lab/feed.py mem 0 32, trace_mem_0.json: [batch start, photos ready, training step done] in ms
const T = [[0, 30, 38], [38, 64, 72], [72, 99, 107], [107, 134, 142], [142, 168, 176], [176, 203, 211], [211, 238, 246], [246, 271, 279], [279, 303, 311], [311, 337, 345], [345, 373, 381], [381, 406, 414], [414, 456, 465], [465, 494, 502]]
const S = 777 / 502
const X = (ms: number) => 96 + ms * S
</script>

<template>
  <svg class="busy" viewBox="0 0 877 236" role="img" aria-label="Fourteen batches in half a second. The CPU works most of the time, the GPU gets short bursts of 8 milliseconds between waits of 27.">
    <text class="lab" x="0" y="50">CPU</text>
    <text class="lab hl" x="0" y="150">GPU</text>
    <rect class="lane" x="96" y="14" width="777" height="72" />
    <rect class="lane" x="96" y="114" width="777" height="72" />
    <g v-if="shown">
      <rect v-for="(t, i) in T" :key="i" class="cpu" :x="X(t[0])" y="14" :width="(t[1] - t[0]) * S" height="72" />
      <rect v-for="(t, i) in T" :key="'g' + i" class="gpu" :x="X(t[1])" y="114" :width="(t[2] - t[1]) * S" height="72" />
    </g>
    <g v-else>
      <text class="q" x="484" y="52">gets 32 photos ready: flip, rotate, change the colours</text>
      <text class="q" x="484" y="152">forward, backward, update</text>
    </g>
    <text class="ax" x="96" y="216">0 s</text><text class="ax end" x="873" y="216">0.5 s</text>
  </svg>
</template>

<style scoped>
.busy {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 24px;
  dominant-baseline: central;
}
.lab {
  font-size: 32px;
  font-weight: 700;
}
.hl {
  fill: var(--accent);
}
.lane {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.cpu {
  fill: var(--outline);
}
.gpu {
  fill: var(--accent);
}
.q {
  text-anchor: middle;
}
.ax {
  fill: var(--muted);
  font-size: 19px;
}
.end {
  text-anchor: end;
}
</style>
