<!-- What an experiment tracker stores about one run. The fields are the ones on the Overview tab of a W&B run. -->
<script setup lang="ts">
const G = [
  { q: 'What did I ask for?', rows: [['config', 'seed 42, lr 0.001, batch 32'], ['command', 'train.py epochs=10']] },
  { q: 'What did it run on?', rows: [['git commit', '07ba179'], ['packages', 'torch 2.7.1, and all the rest'], ['machine', 'Linux, i7-7700HQ']] },
  { q: 'What came out?', rows: [['accuracy', '90.6%'], ['model', 'rps-model:v3']] },
]
</script>

<template>
  <div class="card">
    <div class="top"><simple-icons-weightsandbiases class="logo" /><b>run</b> misty-paper-42 <span>finished</span></div>
    <div v-for="g in G" :key="g.q" class="group">
      <div class="q">{{ g.q }}</div>
      <div><div v-for="[k, v] in g.rows" :key="k" class="row"><span>{{ k }}</span><code>{{ v }}</code></div></div>
    </div>
  </div>
</template>

<style scoped>
.card { overflow: hidden; border: 2px solid var(--outline); border-radius: 8px; background: var(--surface); }
.top { display: flex; gap: 0.6rem; align-items: center; padding: 0.55rem 1.1rem; background: var(--line); font-size: 1.25rem; }
.logo { color: var(--ink); }
.top span { margin-left: auto; color: var(--muted); font-size: 1.05rem; }
.group { display: grid; grid-template-columns: 13.5rem 1fr; align-items: center; padding: 0.65rem 1.1rem; border-top: 1px solid var(--line); }
.q { color: var(--accent); font-size: 1.3rem; font-weight: 700; }
.row { display: grid; grid-template-columns: 8rem 1fr; align-items: center; min-height: 2.1rem; font-size: 1.15rem; }
.row span { color: var(--muted); }
.row code { background: none !important; font-size: 1.05rem !important; }
</style>
