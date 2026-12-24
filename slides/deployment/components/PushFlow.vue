<!-- Continuous deployment: from a push to a new revision. -->
<script setup lang="ts">
const S = [
  ['git push', 'you'],
  ['Cloud Build', 'builds the image'],
  ['Artifact Registry', 'stores it'],
  ['Cloud Run', 'starts a new revision'],
]
</script>

<template>
  <div class="flow">
    <template v-for="([a, b], i) in S" :key="a">
      <mdi-arrow-right-bold v-if="i" class="arr" />
      <div :class="{ hl: i === 3 }"><b>{{ a }}</b><span>{{ b }}</span></div>
    </template>
  </div>
</template>

<style scoped>
.flow {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.flow > div {
  padding: 0.35rem 1rem 0.45rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
b,
span {
  display: block;
  line-height: 1.3;
}
b {
  font-size: 1.2rem;
}
span {
  color: var(--muted);
  font-size: 1.05rem;
}
.flow > .hl {
  border-color: var(--accent);
}
.arr {
  color: var(--accent);
  font-size: 1.7rem;
}
</style>
