<!-- Three triggers, one machine: ordinary CI and the two continuous machine learning cases of the exercises. -->
<script setup lang="ts">
import { useSlideContext } from '@slidev/client'
const { $clicks } = useSlideContext()
const ROWS = [
  { when: 'Somebody pushes code', run: 'Run the tests', out: 'a green check, or a red cross', tag: 'CI' },
  { when: 'The data pipeline changes', run: 'Build the dataset, count and plot it', out: 'a comment on the pull request: 2,370 images, 3 classes', tag: 'CML' },
  { when: 'A new model is staged', run: 'Test it: is it fast enough?', out: 'the model gets the name “production”', tag: 'CML' },
]
</script>

<template>
  <div class="rows">
    <div class="head"><span>When this happens …</span><span>… the machine does this …</span><span>… and you get this</span></div>
    <div v-for="(r, i) in ROWS" :key="i" class="row" :class="{ hl: r.tag === 'CML', off: $clicks < i }">
      <div class="cell"><i>{{ r.tag }}</i>{{ r.when }}</div>
      <mdi-arrow-right-bold class="arrow" />
      <div class="cell">{{ r.run }}</div>
      <mdi-arrow-right-bold class="arrow" />
      <div class="cell">{{ r.out }}</div>
    </div>
  </div>
</template>

<style scoped>
.rows {
  display: grid;
  gap: 0.9rem;
}
.head,
.row {
  display: grid;
  grid-template-columns: 1fr 1.6rem 1fr 1.6rem 1.15fr;
  gap: 0.6rem;
  align-items: center;
}
.head {
  grid-template-columns: 1fr 1fr 1.15fr;
  gap: 2.6rem;
  color: var(--muted);
  font-size: 1.15rem;
}
.cell {
  display: grid;
  align-content: center;
  height: 5.7rem;
  padding: 0.4rem 1rem;
  border: 2px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  font-size: 1.32rem;
  font-weight: 600;
  line-height: 1.25;
}
.cell i {
  color: var(--muted);
  font-size: 0.95rem;
  font-style: normal;
  letter-spacing: 0.06em;
}
.hl .cell:first-child {
  border-color: var(--accent);
}
.hl i {
  color: var(--accent);
}
.off {
  visibility: hidden;
}
.arrow {
  width: 1.7rem;
  height: 1.7rem;
  color: var(--muted);
}
</style>
