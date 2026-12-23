<!-- The 15 course days from pages/timeplan.md. p marks a project day. -->
<script setup lang="ts">
const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
const WEEKS = [
  { from: 4, days: ['Deep learning software', 'What is MLOps?', 'Reproducibility', 'Data foundations', 'p:Project'] },
  { from: 11, days: ['Continuous integration', 'The cloud', 'Deployment', 'p:Project', 'p:Project'] },
  { from: 18, days: ['Monitoring', 'Scalable applications', 'p:Project', 'p:Project', 'p:Project'] },
]
</script>

<template>
  <div class="cal">
    <div></div>
    <div v-for="d in DAYS" :key="d" class="head">{{ d }}</div>
    <template v-for="(w, i) in WEEKS" :key="i">
      <div class="wk">Week {{ i + 1 }}</div>
      <div v-for="(t, j) in w.days" :key="j" class="day" :class="{ project: t.startsWith('p:'), today: i === 0 && j === 0 }">
        <span class="date">{{ w.from + j }} Jan</span>
        <span class="topic">{{ t.replace('p:', '') }}</span>
        <span v-if="i === 0 && j === 0" class="here">you are here</span>
        <span v-if="i === 2 && j === 2" class="here">summary lecture</span>
        <span v-if="i === 2 && j === 4" class="here">report due</span>
      </div>
    </template>
  </div>
</template>

<style scoped>
.cal {
  display: grid;
  grid-template-columns: 4.6rem repeat(5, 1fr);
  gap: 0.5rem;
}
.head {
  color: var(--muted);
  font-size: 1.05rem;
}
.wk {
  align-self: center;
  font-weight: 600;
}
.day {
  display: flex;
  flex-direction: column;
  height: 6.35rem;
  padding: 0.4rem 0.7rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  line-height: 1.2;
}
.date,
.here {
  font-size: 0.95rem;
}
.topic {
  margin-top: 0.1rem;
  font-size: 1.2rem;
  font-weight: 600;
}
.here {
  margin-top: auto;
}
.project {
  border-color: var(--ink);
  background: var(--ink);
  color: var(--paper);
}
.today {
  border-color: var(--accent);
  background: var(--accent);
  color: var(--on-accent);
}
</style>
