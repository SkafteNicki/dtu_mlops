<!-- ResNet-18, photos per second for 1, 8 and 32 photos per batch, on a CPU and on a GPU. Each panel has its own scale. -->
<script setup lang="ts">
// src: lab/batch.py
const PANELS = [
  { name: 'CPU', v: [29, 29, 29], times: '× 1', wait: 'but the first passenger waits 1.1 s' },
  { name: 'GPU', v: [303, 622, 740], times: '× 2.4', wait: 'but the first passenger waits 43 ms' },
]
</script>

<template>
  <div class="panels">
    <div v-for="p in PANELS" :key="p.name">
      <div class="name">{{ p.name }} <span>photos per second</span></div>
      <div v-for="(v, i) in p.v" :key="i" class="row">
        <span class="lot">{{ [1, 8, 32][i] }} at a time</span>
        <i :class="{ hl: i === 2 }" :style="{ width: `${(v / p.v[2]) * 11}rem` }" /><b>{{ v }}</b>
      </div>
      <div class="end"><b>{{ p.times }}</b> {{ p.wait }}</div>
    </div>
  </div>
</template>

<style scoped>
.panels {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.6rem;
}
.name {
  margin-bottom: 0.2rem;
  font-size: 1.5rem;
  font-weight: 700;
}
.name span {
  color: var(--muted);
  font-size: 1.1rem;
  font-weight: 400;
}
.row {
  display: flex;
  gap: 0.6rem;
  align-items: center;
  height: 1.8rem;
  font-size: 1.2rem;
}
.lot {
  width: 7rem;
}
.row i {
  height: 1.5rem;
  background: var(--outline);
}
.row .hl {
  background: var(--accent);
}
.end {
  margin-top: 0.3rem;
  font-size: 1.2rem;
}
.end b {
  margin-right: 0.3rem;
  color: var(--accent);
  font-size: 1.7rem;
}
</style>
