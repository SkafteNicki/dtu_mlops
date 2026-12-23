<!-- src: Shen & Tamkin 2026, arXiv:2601.20245v3, section 6: mean quiz score per way of using the AI assistant. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
const ROWS = [
  ['Gets the code, then asks how it works', 86, 2],
  ['Asks for code and an explanation', 68, 3],
  ['Asks about concepts, writes the code', 65, 7],
  ['Lets the AI write everything', 39, 4],
  ['Starts with questions, ends up delegating', 35, 4],
  ['Lets the AI fix it, again and again', 24, 4],
] as [string, number, number][]
</script>

<template>
  <div class="bars">
    <div class="row head"><span class="name">How they used the AI</span><span>Average quiz score</span></div>
    <div v-for="([name, score, n], i) in ROWS" :key="name" class="row" :class="{ low: i > 2, gap: i === 3 }">
      <span class="name">{{ name }}</span>
      <span class="track" :class="{ off: !shown }"><span class="bar" :style="{ width: shown ? `${score * 0.8}%` : '0%' }"></span><b>{{ score }}%</b><small>{{ n }} people</small></span>
    </div>
  </div>
</template>

<style scoped>
.row {
  display: grid;
  grid-template-columns: 24rem 1fr;
  gap: 0.9rem;
  align-items: center;
  height: 2.75rem;
  font-size: 1.25rem;
}
.head {
  height: 1.8rem;
  color: var(--muted);
  font-size: 1.05rem;
}
.gap {
  margin-top: 0.7rem;
}
.name {
  text-align: right;
}
.track {
  display: flex;
  gap: 0.6rem;
  align-items: center;
  height: 2.2rem;
  border-left: 2px solid var(--outline);
}
.bar {
  height: 100%;
  background: var(--outline);
  transition: width 0.6s;
}
.low .bar {
  background: var(--accent);
}
.off b,
.off small {
  visibility: hidden;
}
b {
  font-size: 1.45rem;
}
small {
  color: var(--muted);
  font-size: 0.95rem;
  white-space: nowrap;
}
</style>
