<!-- Where should I run my stuff? Red is what you take care of yourself, grey is what Google does. -->
<script setup lang="ts">
const LAYERS = ['your code', 'container', 'how many copies', 'the machine']
const COLS = [
  { name: 'Cloud Run functions', mine: [1, 0, 0, 0], use: 'one Python function', today: true },
  { name: 'Cloud Run', mine: [1, 1, 0, 0], use: 'any container', today: true },
  { name: 'Kubernetes Engine', mine: [1, 1, 1, 0], use: 'many services, a team to run them' },
  { name: 'Compute Engine', mine: [1, 1, 1, 1], use: 'a plain VM, like yesterday' },
]
</script>

<template>
  <div class="cols">
    <div v-for="c in COLS" :key="c.name">
      <div class="name">{{ c.name }}</div>
      <div v-for="(l, i) in LAYERS" :key="l" class="layer" :class="{ mine: c.mine[i] }">{{ l }}</div>
      <div class="use">{{ c.use }}</div>
      <span v-if="c.today" class="tag solid">today</span>
    </div>
  </div>
</template>

<style scoped>
.cols {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1rem;
}
.name {
  margin-bottom: 0.45rem;
  font-size: 1.3rem;
  font-weight: 700;
  white-space: nowrap;
}
.layer {
  display: grid;
  height: 2.45rem;
  margin-bottom: 0.35rem;
  border: 1.5px solid var(--outline);
  border-radius: 4px;
  background: var(--surface);
  color: var(--muted);
  font-size: 1.15rem;
  place-items: center;
}
.mine {
  border-color: var(--accent);
  background: var(--accent);
  color: var(--on-accent);
  font-weight: 600;
}
.use {
  margin: 0.3rem 0;
  font-size: 1.15rem;
  line-height: 1.25;
}
</style>
