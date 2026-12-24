<!-- Vote first, then the waterfall. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const OPTIONS = ['A smaller model', 'A bigger server', 'ONNX instead of PyTorch', 'The photo']
</script>

<template>
  <div v-if="step === 0" class="ask">
    <div class="lead">A stranger sends a photo and waits. You may fix <b>one</b> thing today.</div>
    <div class="opts">
      <div v-for="(o, i) in OPTIONS" :key="o"><b>{{ 'ABCD'[i] }}</b> {{ o }}</div>
    </div>
  </div>
  <Waterfall v-else :step="step" />
</template>

<style scoped>
.ask {
  display: grid;
  gap: 1.8rem;
  align-content: center;
  height: 22rem;
}
.lead {
  font-size: 1.7rem;
}
.opts {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.1rem;
}
.opts > div {
  padding: 1.5rem 1.4rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  font-size: 1.6rem;
}
.opts b {
  margin-right: 0.6rem;
  color: var(--accent);
  font-size: 2rem;
}
</style>
