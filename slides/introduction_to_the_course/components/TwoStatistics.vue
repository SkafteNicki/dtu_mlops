<!-- src: DTU course evaluation for 02476, January 2026, questions 1.1 and 2.1 (64 answers). -->
<script setup lang="ts">
const CHARTS = [
  {
    title: '“I have learned a lot”',
    rows: [
      ['completely agree', 58],
      ['agree', 6],
      ['neutral', 0],
      ['disagree', 0],
      ['completely disagree', 0],
    ],
    hot: [0],
  },
  {
    title: 'Time spent, against 45 hours a week',
    rows: [
      ['much more', 13],
      ['more', 23],
      ['the same', 24],
      ['less', 4],
      ['much less', 0],
    ],
    hot: [0, 1],
  },
] as { title: string; rows: [string, number][]; hot: number[] }[]
</script>

<template>
  <div class="charts">
    <div v-for="c in CHARTS" :key="c.title">
      <h2>{{ c.title }}</h2>
      <div v-for="([name, n], i) in c.rows" :key="name" class="row">
        <span class="name">{{ name }}</span>
        <span class="track"><span class="bar" :class="{ hot: c.hot.includes(i) }" :style="{ width: `${(n / 58) * 84}%` }"></span><b>{{ n }}</b></span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.charts {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2.4rem;
}
h2 {
  margin-top: 0 !important;
}
.row {
  display: grid;
  grid-template-columns: 6.6rem 1fr;
  gap: 0.7rem;
  align-items: center;
  height: 3.15rem;
  line-height: 1.1;
}
.name {
  text-align: right;
}
.track {
  display: flex;
  gap: 0.5rem;
  align-items: center;
  height: 2.3rem;
  border-left: 2px solid var(--outline);
}
.bar {
  height: 100%;
  background: var(--outline);
}
.bar.hot {
  background: var(--accent);
}
b {
  font-size: 1.3rem;
}
</style>
