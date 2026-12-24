<!-- The live model and the candidate of the module Closing the loop (24 photos, equal share) on the two test sets. -->
<script setup lang="ts">
const SETS = [
  { name: 'Real hands', sub: '150 photos it never saw', live: 36, cand: 85 },
  { name: 'The old test set', sub: '372 computer-made hands', live: 93, cand: 78 },
]
</script>

<template>
  <div class="gate">
    <div v-for="(s, i) in SETS" :key="s.name" class="set">
      <div class="head"><b>{{ s.name }}</b><span>{{ s.sub }}</span></div>
      <div class="row"><span>live</span><div class="bar" :style="{ width: `${s.live * 0.68}%` }"></div><b>{{ s.live }}%</b></div>
      <div class="row"><span>candidate</span><div class="bar new" :style="{ width: `${s.cand * 0.68}%` }"></div><b>{{ s.cand }}%</b></div>
      <div class="diff" :class="{ red: i === 0 }"><mdi-arrow-up-bold v-if="i === 0" /><mdi-arrow-down-bold v-else /> {{ Math.abs(s.cand - s.live) }} points</div>
    </div>
  </div>
</template>

<style scoped>
.gate {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 40px;
}
.set {
  padding-top: 10px;
  border-top: 2px solid var(--ink);
}
.head {
  margin-bottom: 10px;
}
.head b {
  display: block;
  font-size: 1.5rem;
}
.head span {
  color: var(--muted);
}
.row {
  display: flex;
  gap: 12px;
  align-items: center;
  height: 46px;
  font-size: 1.15rem;
}
.row > span {
  width: 84px;
}
.row b {
  font-size: 1.5rem;
}
.bar {
  height: 30px;
  background: var(--outline);
}
.bar.new {
  background: var(--accent);
}
.row:has(.bar) .bar {
  max-width: 62%;
}
.diff {
  display: flex;
  gap: 8px;
  align-items: center;
  margin-top: 8px;
  font-size: 1.35rem;
  font-weight: 700;
}
.red {
  color: var(--accent);
}
</style>
