<!-- The summary: every fix of today, what we got and what it costs. From free to expensive. -->
<script setup lang="ts">
// src: lab/sweep.log, lab/ort.py; DistilBERT: Sanh et al. 2019
defineProps<{ items: string[][] }>()
</script>

<template>
  <table class="prices">
    <thead><tr><th>Slow?</th><th>Try</th><th>You get</th><th>Price</th></tr></thead>
    <tbody>
      <tr v-for="r in items" :key="r[1]"><td v-for="(c, i) in r" :key="i" v-html="c" /></tr>
    </tbody>
  </table>
</template>

<style scoped>
.prices {
  font-size: 1.22rem !important;
}
.prices :deep(td) {
  padding: 0.4rem 0.6rem !important;
}
.prices :deep(td) {
  white-space: nowrap;
}
.prices :deep(td:nth-child(1)) {
  width: 8.5rem;
  color: var(--muted);
}
.prices :deep(td:nth-child(2)) {
  width: 18.5rem;
  font-weight: 700;
}
.prices :deep(td:nth-child(3)) {
  color: var(--accent);
  font-weight: 700;
}
</style>
