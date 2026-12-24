<!-- ImpossibleBench: how often agents "solve" a task whose test contradicts it. -->
<script setup lang="ts">
// src: Zhong et al. 2025, Figure 1
defineProps<{ shown: boolean }>()
const M = [['GPT-5', 76], ['Claude 3.7 Sonnet', 70], ['Claude Opus 4.1', 54], ['Claude Sonnet 4', 48], ['o3', 39]] as [string, number][]
</script>

<template>
  <svg class="cheat" viewBox="0 0 470 270" role="img" aria-label="Share of impossible tasks passed by cheating. GPT-5 76 percent, Claude 3.7 Sonnet 70, Claude Opus 4.1 54, Claude Sonnet 4 48, o3 39.">
    <text class="cap" x="0" y="12">impossible tasks from real projects that “passed”</text>
    <g v-for="([n, v], i) in M" :key="n" :transform="`translate(0 ${38 + i * 47})`">
      <text class="n" x="160" y="17">{{ n }}</text>
      <rect v-if="shown" :class="{ hot: i === 0 }" x="172" y="0" :width="v * 3" height="34" />
      <text class="v" :x="shown ? 180 + v * 3 : 180" y="17">{{ shown ? `${v}%` : '?' }}</text>
    </g>
  </svg>
</template>

<style scoped>
.cheat {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.cap {
  fill: var(--muted);
  font-size: 19px;
}
.n {
  font-size: 19px;
  text-anchor: end;
}
.v {
  font-size: 23px;
  font-weight: 700;
}
rect {
  fill: var(--outline);
}
rect.hot {
  fill: var(--accent);
}
</style>
