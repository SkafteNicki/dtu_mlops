<!-- 150 squares, one per Google Cloud product; the six we use today are lit when `lit` is set. -->
<script setup lang="ts">
defineProps<{ lit?: boolean }>()
const OURS = [18, 47, 63, 88, 104, 136]
</script>

<template>
  <div class="wall" role="img" aria-label="150 small squares, one per Google Cloud product">
    <i v-for="n in 150" :key="n" :class="{ on: lit && OURS.includes(n) }"></i>
  </div>
</template>

<style scoped>
.wall {
  display: grid;
  grid-template-columns: repeat(25, 1fr);
  gap: 6px;
}
i {
  height: var(--cell, 33px);
  border: 1.5px solid var(--outline);
  border-radius: 3px;
  background: var(--surface);
  transition: background 0.3s;
}
.on {
  border-color: var(--accent);
  background: var(--accent);
}
</style>
