<!-- The six project days and the checklist. src: pages/projects.md, "Project days" and "Project checklist". -->
<script setup lang="ts">
const DAYS = [
  { d: 'Fri 8', t: 'Get going', s: 'idea, repo, first code', due: 'Hand in: link' },
  { d: 'Thu 14', t: 'Catch up', s: 'finish week 1, start week 2' },
  { d: 'Fri 15', t: 'Go online', s: 'CI, cloud, a deployed API' },
  { d: 'Wed 20', t: 'Watch it', s: 'begin on week 3 and the report' },
  { d: 'Thu 21', t: 'Draw it', s: 'one figure of the whole system' },
  { d: 'Fri 22', t: 'Finish', s: 'the report, and your own agent traces', due: 'By midnight' },
]
const LIST: [string, number, string][] = [
  ['Week 1', 20, 'git, Docker, configs, logging'],
  ['Week 2', 18, 'tests, CI, cloud, API'],
  ['Week 3', 9, 'monitoring, closing the loop'],
  ['Extra', 6, 'documentation, a drawing'],
]
</script>

<template>
  <div>
    <div class="days">
      <div v-for="x in DAYS" :key="x.d" class="day" :class="{ due: x.due }">
        <span class="date">{{ x.d }}</span><b>{{ x.t }}</b><span>{{ x.s }}</span>
        <span v-if="x.due" class="tagline">{{ x.due }}</span>
      </div>
    </div>
    <div class="list">
      <div v-for="[w, n, s] in LIST" :key="w">
        <h3>{{ w }}</h3>
        <div class="boxes"><i v-for="k in n" :key="k"></i></div>
        <div class="sub">{{ s }}</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.days {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 0.6rem;
}
.day {
  display: flex;
  flex-direction: column;
  height: 11.6rem;
  padding: 0.55rem 0.7rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  font-size: 1.12rem;
  line-height: 1.25;
}
.day b {
  margin-bottom: 0.25rem;
  font-size: 1.4rem;
}
.date {
  color: var(--muted);
}
.due {
  border-color: var(--accent);
}
.tagline {
  margin: auto -0.7rem -0.55rem;
  padding: 0.35rem 0.7rem;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 1.02rem;
  font-weight: 600;
}
.list {
  display: grid;
  grid-template-columns: 20fr 18fr 13fr 11fr;
  gap: 1.3rem;
  margin-top: 1.1rem;
}
.list h3 {
  margin: 0 0 0.3rem;
}
.boxes {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  align-content: flex-start;
  height: 3.1rem;
}
i {
  width: 1.3rem;
  height: 1.3rem;
  border: 2px solid var(--ink);
  border-radius: 3px;
}
.sub {
  margin-top: 0.25rem;
  color: var(--muted);
  font-size: 1.05rem;
  line-height: 1.25;
}
</style>
