<!-- Worldwide cloud market share, Q3 2026, Synergy Research Group. -->
<script setup lang="ts">
const SHARES = [
  ['Amazon', 26],
  ['Microsoft', 19],
  ['Google', 16],
] as const
</script>

<template>
  <div class="shares" role="img" aria-label="Amazon 26 percent, Microsoft 19 percent, Google 16 percent">
    <div v-for="[name, share] in SHARES" :key="name" class="row">
      <span class="name">{{ name }}</span>
      <span class="bar" :class="{ hl: name === 'Google' }" :style="{ width: `${share * 2.2}%` }"></span>
      <b>{{ share }}%</b>
    </div>
  </div>
</template>

<style scoped>
.row {
  display: flex;
  gap: 0.9rem;
  align-items: center;
  margin-bottom: 1.7rem;
}
.name {
  flex: none;
  width: 8rem;
  font-size: 1.75rem;
  font-weight: 600;
}
.bar {
  height: 5.6rem;
  background: var(--outline);
}
.bar.hl {
  background: var(--accent);
}
b {
  font-size: 2.6rem;
}
</style>
