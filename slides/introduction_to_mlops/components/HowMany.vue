<!-- Three answers to "how many reach production?", with where each number comes from. -->
<script setup lang="ts">
const ROWS = [
  { p: 13, what: 'the famous one, from a 2019 article. It names no source [4]' },
  { p: 32, what: 'of data scientists say their models are usually deployed [5]' },
  { p: 48, what: 'of AI projects, in a survey of 644 respondents [6]', hl: true },
]
</script>

<template>
  <div class="rows">
    <div v-for="r in ROWS" :key="r.p" :class="{ hl: r.hl }">
      <b>{{ r.p }}%</b>
      <span class="track"><i :style="{ width: `${r.p}%` }" /></span>
      <span>{{ r.what }}</span>
    </div>
  </div>
</template>

<style scoped>
.rows {
  display: grid;
  gap: 0.5rem;
}
.rows > div {
  display: grid;
  grid-template-columns: 4rem 11rem 1fr;
  gap: 0.9rem;
  align-items: center;
  font-size: 1.2rem;
}
b {
  font-size: 1.6rem;
  text-align: right;
}
.track {
  height: 1.4rem;
  border: 1.5px solid var(--outline);
}
i {
  display: block;
  height: 100%;
  background: var(--outline);
}
.hl b {
  color: var(--accent);
}
.hl i {
  background: var(--accent);
}
</style>
