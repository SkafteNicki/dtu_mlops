<!-- Total computing time: training once (flat) against answering photo by photo (keeps growing). -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
// src: training 10 epochs x 2.8 s = 28 s; one answer 1.7 ms (PyTorch, CPU, tmp/deployment/lab)
const X = (n: number) => 70 + (n / 60000) * 480
// crossing at 28 s / 1.7 ms = 16,500 photos, called 17,000
const Y = (s: number) => 226 - (s / 102) * 206
</script>

<template>
  <svg class="once" viewBox="56 0 510 276" role="img" aria-label="Training takes 28 seconds, once. Answering passes that after about 17,000 photos and keeps growing.">
    <path class="axis" d="M70,8 V226 H558" />
    <text class="ax" x="70" y="252">0 photos</text><text class="ax end" x="558" y="252">60,000 photos</text>
    <path class="train" :d="`M70,${Y(28)} H558`" />
    <text class="tr" x="552" :y="Y(28) - 20">training, once: 28 s</text>
    <g v-if="shown">
      <path class="serve" :d="`M${X(0)},${Y(0)} L${X(60000)},${Y(102)}`" />
      <text class="sv" :x="X(44000)" :y="Y(92)">answering, 1.7 ms each</text>
      <circle class="dot" :cx="X(16500)" :cy="Y(28)" r="9" />
      <text class="cross" :x="X(16500) + 20" :y="Y(28) + 28">17,000 photos</text>
    </g>
  </svg>
</template>

<style scoped>
.once {
  display: block;
  width: 100%;
}
.axis {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2.5px;
}
.train {
  stroke: var(--outline);
  stroke-width: 6px;
}
.serve {
  stroke: var(--accent);
  stroke-width: 6px;
}
.dot {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 25px;
  font-weight: 600;
  dominant-baseline: central;
}
.ax {
  fill: var(--muted);
  font-size: 20px;
  font-weight: 400;
}
.end,
.tr,
.sv {
  text-anchor: end;
}
.sv {
  fill: var(--accent);
}
.cross {
  font-size: 30px;
  font-weight: 700;
}
</style>
