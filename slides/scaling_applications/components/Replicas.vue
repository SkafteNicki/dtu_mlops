<!-- Distributed data parallel: every GPU has the whole model and its own photos; only the gradients travel. -->
<script setup lang="ts">
import rock from '../images/rock.jpg'
import paper from '../images/paper.jpg'
import scissors from '../images/scissors.jpg'

const PHOTOS = [
  [rock, paper],
  [scissors, rock],
  [paper, scissors],
  [rock, scissors],
]
</script>

<template>
  <svg class="ddp" viewBox="0 0 877 318" role="img" aria-label="Four GPUs. Each has its own photos, the whole model and the same average gradient.">
    <g v-for="(p, i) in PHOTOS" :key="i" :transform="`translate(${150 + i * 184} 0)`">
      <rect class="gpu" x="0" y="2" width="172" height="222" rx="10" />
      <image v-for="(src, j) in p" :key="j" :href="src" :x="19 + j * 70" y="16" width="64" height="64" />
      <rect class="model" x="19" y="92" width="134" height="54" rx="6" />
      <text class="on" x="86" y="120">whole model</text>
      <text class="mine" x="86" y="184">{{ ['+7', '+5', '−2', '+2'][i] }}</text>
      <path class="line" d="M86,224 V252" />
      <text class="avg" x="86" y="298">+3</text>
    </g>
    <path class="bus" d="M170,254 H860" />
    <text class="side" x="0" y="48">own photos</text>
    <text class="side" x="0" y="120">same model</text>
    <text class="side" x="0" y="184">own gradient</text>
    <text class="side hl" x="0" y="254">all-reduce</text>
    <text class="side" x="0" y="298">same average</text>
  </svg>
</template>

<style scoped>
.ddp {
  display: block;
  width: 94%;
  margin: 0 auto;
}
.gpu {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.model {
  fill: var(--outline);
}
.line,
.bus {
  stroke: var(--accent);
  stroke-width: 5px;
}
.bus {
  stroke-width: 14px;
  stroke-linecap: round;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.on {
  font-size: 21px;
  font-weight: 600;
}
.mine {
  font-size: 34px;
  font-weight: 700;
}
.avg {
  fill: var(--accent);
  font-size: 34px;
  font-weight: 700;
}
.side {
  font-size: 21px;
  text-anchor: start;
}
.hl {
  fill: var(--accent);
  font-weight: 700;
}
</style>
