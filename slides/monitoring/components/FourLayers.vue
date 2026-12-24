<!-- The four monitoring layers of the course, from the machine up to the model. One layer per click, bottom first. -->
<script setup lang="ts">
defineProps<{ step: number }>()

const LAYERS = [
  { name: 'Model', ask: 'Is the answer right?', look: 'accuracy, or a proxy', need: 'somebody to tell you the truth' },
  { name: 'Data', ask: 'Are these the photos I know?', look: 'brightness, contrast', need: 'the photos, and something to compare with' },
  { name: 'Service', ask: 'Do I answer, and fast?', look: 'requests, latency, errors', need: 'a few lines in your API' },
  { name: 'System', ask: 'Is the machine alive?', look: 'CPU, memory, disk', need: 'nothing, the cloud shows it' },
]
</script>

<template>
  <div class="layers">
    <div class="head"><span></span><span>what you look at</span><span>what it costs you</span></div>
    <div v-for="(l, i) in LAYERS" :key="l.name" class="layer" :class="{ off: step < 3 - i, upper: i < 2 }">
      <div><b>{{ l.name }}</b><em>{{ l.ask }}</em></div>
      <span>{{ l.look }}</span>
      <span>{{ l.need }}</span>
    </div>
  </div>
</template>

<style scoped>
.layers {
  display: grid;
  gap: 9px;
}
.head,
.layer {
  display: grid;
  grid-template-columns: 1.45fr 1fr 1.15fr;
  gap: 24px;
  align-items: center;
}
.head {
  padding: 0 20px;
  color: var(--muted);
  font-size: 1.05rem;
}
.layer {
  height: 68px;
  padding: 0 20px;
  border-left: 6px solid var(--outline);
  border-radius: 4px;
  background: var(--surface);
  font-size: 1.2rem;
  line-height: 1.25;
  transition: opacity 0.25s;
}
.layer.upper {
  border-color: var(--accent);
}
.layer b {
  display: block;
  font-size: 1.4rem;
}
.layer em {
  color: var(--muted);
  font-size: 1.15rem;
  font-style: normal;
}
.off {
  opacity: 0;
}
</style>
