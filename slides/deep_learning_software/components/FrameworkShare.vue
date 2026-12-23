<!-- Left: Linux Foundation 2024, Fig. 9. Right: ML Contests 2025, winning solutions. -->
<script setup lang="ts">
const SURVEY: [string, number][] = [
  ['PyTorch', 63],
  ['TensorFlow', 50],
  ['JAX', 6],
]
</script>

<template>
  <svg class="share" viewBox="0 0 877 304" role="img" aria-label="Survey: PyTorch 63, TensorFlow 50, JAX 6 percent. Competition winners: 44 PyTorch, 1 TensorFlow.">
    <text class="head" x="0" y="14">Organizations building generative AI, 2024</text>
    <g v-for="([name, v], i) in SURVEY" :key="name" :transform="`translate(0 ${46 + i * 88})`" :class="{ hot: i === 0 }">
      <text x="0" y="35">{{ name }}</text>
      <rect x="120" y="0" :width="v * 3.6" height="68" />
      <text class="val" :x="130 + v * 3.6" y="36">{{ v }}%</text>
    </g>
    <g transform="translate(486 0)">
      <text class="head" x="0" y="14">Solutions that won ML competitions, 2025</text>
      <g transform="translate(0 46)">
        <rect v-for="i in 45" :key="i" :class="i <= 44 ? 'pt' : 'tf'" :x="((i - 1) % 9) * 43" :y="Math.floor((i - 1) / 9) * 41" width="36" height="34" rx="3" />
      </g>
      <text class="cap" x="0" y="276"><tspan class="n">44</tspan> PyTorch</text>
      <text class="cap end" x="380" y="276"><tspan class="n2">1</tspan> TensorFlow ↑</text>
    </g>
  </svg>
</template>

<style scoped>
.share {
  display: block;
  width: 100%;
}
rect {
  fill: var(--outline);
}
.hot rect,
.pt {
  fill: var(--accent);
}
.tf {
  fill: var(--ink);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  dominant-baseline: central;
}
.head {
  font-weight: 600;
}
.val {
  font-size: 27px;
  font-weight: 700;
}
.hot .val,
.n {
  fill: var(--accent);
}
.n,
.n2 {
  font-size: 32px;
  font-weight: 700;
}
.end {
  text-anchor: end;
}
</style>
