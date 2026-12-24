<!-- Four project ideas against four questions. The avocado is filled in from the start; `shown` fills in the rest. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
const QUESTIONS = ['Under 1 GB of data?', 'A small model to start from?', 'Can you collect more yourself?', 'Can a stranger try it?']
const IDEAS = [
  { icon: 'avo', name: 'Is my avocado ripe?', good: true, a: [[1, '0.5 GB'], [1, 'ResNet-18'], [1, 'buy avocados'], [1, 'take a photo']] },
  { icon: 'brain', name: 'Find tumours in brain scans', good: false, a: [[0, 'use a subset'], [1, 'MONAI has some'], [0, 'please don’t'], [0, 'who brings a brain scan?']] },
  { icon: 'llm', name: 'Train a ChatGPT from scratch', good: false, a: [[0, 'the internet'], [0, '“from scratch”'], [1, 'sure'], [1, 'in 2031']] },
  { icon: 'bolt', name: 'Tomorrow’s electricity price', good: true, a: [[1, 'a table'], [1, 'start with yesterday’s'], [1, 'arrives every day'], [1, 'when to do laundry']] },
] as { icon: string; name: string; good: boolean; a: [number, string][] }[]
</script>

<template>
  <div class="grid4">
    <div></div>
    <div v-for="q in QUESTIONS" :key="q" class="q">{{ q }}</div>
    <template v-for="(d, i) in IDEAS" :key="d.name">
      <div class="idea" :class="{ good: d.good && (shown || i === 0) }">
        <b>{{ 'ABCD'[i] }}</b>
        <span>{{ d.name }}</span>
      </div>
      <div v-for="([ok, why], j) in d.a" :key="j" class="cell" :class="{ no: !ok && shown }">
        <template v-if="shown || i === 0"><mdi-check-bold v-if="ok" /><mdi-close-thick v-else /><span>{{ why }}</span></template>
      </div>
    </template>
  </div>
</template>

<style scoped>
.grid4 {
  display: grid;
  grid-template-columns: 1.75fr repeat(4, 1fr);
  gap: 0.45rem;
}
.q {
  align-self: end;
  padding: 0 0.3rem 0.2rem;
  font-size: 1.12rem;
  font-weight: 600;
  line-height: 1.2;
}
.idea {
  display: flex;
  gap: 0.8rem;
  align-items: center;
  height: 3.75rem;
  padding: 0 0.9rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  font-size: 1.3rem;
  font-weight: 600;
  line-height: 1.2;
}
.idea b {
  color: var(--accent);
  font-size: 1.8rem;
}
.good {
  border-color: var(--accent);
  background: var(--accent);
  color: var(--on-accent);
}
.good b {
  color: inherit;
}
.cell {
  display: flex;
  gap: 0.45rem;
  align-items: center;
  padding: 0 0.6rem;
  border-radius: 6px;
  background: var(--surface);
  font-size: 1.05rem;
  line-height: 1.15;
}
.cell svg {
  flex: none;
  font-size: 1.4rem;
}
.no {
  color: var(--accent);
  font-weight: 600;
}
</style>
