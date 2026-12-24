<!-- The group agreement: a form the group fills in before any code. -->
<script setup lang="ts">
const LINES = [
  ['We work', 'where, and from when to when'],
  ['We start each day with', 'ten minutes: done, next, stuck'],
  ['Stuck for 30 minutes?', 'say it out loud'],
  ['Nothing reaches main', 'before somebody else has read it'],
  ['Sick, or busy?', 'tell the group the same day'],
]
</script>

<template>
  <div class="form">
    <div class="head">We, the group <span class="blank"></span> , agree:</div>
    <div v-for="[q, a] in LINES" :key="q" class="line"><b>{{ q }}</b><span>{{ a }}</span></div>
    <div class="line last">
      <b>Our ambition</b>
      <span class="boxes"><span><i></i>pass and sleep</span><span><i></i>for the CV</span><span><i></i>sell it to Netto</span></span>
    </div>
  </div>
</template>

<style scoped>
.form {
  padding: 0.9rem 1.5rem 0.7rem;
  border: 1.5px solid var(--outline);
  background: var(--surface);
}
.head {
  padding-bottom: 0.5rem;
  border-bottom: 2px solid var(--ink);
  font-size: 1.45rem;
  font-weight: 700;
}
.blank {
  display: inline-block;
  width: 9rem;
  border-bottom: 1.5px dashed var(--muted);
}
.line {
  display: grid;
  grid-template-columns: 13.8rem 1fr;
  align-items: baseline;
  padding: 0.6rem 0;
  border-bottom: 1px dashed var(--outline);
  font-size: 1.22rem;
  line-height: 1.35;
}
.last {
  grid-template-columns: 8.2rem 1fr;
  border: 0;
}
.boxes {
  display: flex;
  gap: 0.9rem;
  white-space: nowrap;
}
i {
  display: inline-block;
  width: 1.05rem;
  height: 1.05rem;
  margin-right: 0.35rem;
  border: 2px solid var(--ink);
  vertical-align: -0.12rem;
}
</style>
