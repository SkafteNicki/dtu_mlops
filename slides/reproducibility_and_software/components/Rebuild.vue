<!-- Layer caching: change src/train.py and see which layers are rebuilt, for two orders of the same instructions. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const A = [['FROM uv:python3.12', 0], ['COPY . .', 1], ['RUN uv sync', 1], ['ENTRYPOINT train.py', 1]] as const
const B = [['FROM uv:python3.12', 0], ['COPY uv.lock pyproject.toml', 0], ['RUN uv sync (packages)', 0], ['COPY src/, configs/', 1], ['RUN uv sync (your code)', 1], ['ENTRYPOINT train.py', 1]] as const
</script>

<template>
  <svg class="rebuild" viewBox="0 0 877 316" role="img" aria-label="Copy everything first, and a change in train.py reinstalls all 52 packages. Copy the lockfile first, and the packages come from the cache.">
    <g v-for="(s, k) in [{ x: 0, t: 'Copy everything, then install', L: A, h: 52 }, { x: 459, t: 'Install, then copy your code', L: B, h: 34 }]" :key="k" :transform="`translate(${s.x} 0)`">
      <text class="head" x="0" y="14">{{ s.t }}</text>
      <g v-for="([t, hit], i) in s.L" :key="t" :class="{ hit: step > 0 && hit, cached: step > 0 && !hit }">
        <rect x="0" :y="38 + i * (s.h + 6)" width="418" :height="s.h" rx="4" />
        <text class="code" x="14" :y="38 + i * (s.h + 6) + s.h / 2">{{ t }}</text>
        <text v-if="step > 0" class="tag" x="404" :y="38 + i * (s.h + 6) + s.h / 2">{{ hit ? 'rebuilt' : 'cached' }}</text>
      </g>
      <text v-if="step > 0" class="sum" :class="{ bad: k === 0 }" x="0" y="298">{{ k === 0 ? 'Downloads all 52 packages. Again.' : 'Packages come from the cache.' }}</text>
    </g>
  </svg>
</template>

<style scoped>
.rebuild { display: block; width: 100%; }
rect { fill: var(--surface); stroke: var(--outline); stroke-width: 2px; transition: all 0.3s; }
text { fill: var(--ink); font-family: var(--font-sans); font-size: 19px; dominant-baseline: central; }
.head { font-size: 23px; font-weight: 700; }
.code { font-family: var(--font-mono); font-size: 17px; }
.tag { font-size: 18px; font-weight: 600; text-anchor: end; }
.hit rect { fill: var(--accent); stroke: var(--accent); }
.hit text { fill: var(--on-accent); }
.cached text { fill: var(--muted); }
.sum { font-size: 24px; font-weight: 700; }
.bad { fill: var(--accent); }
</style>
