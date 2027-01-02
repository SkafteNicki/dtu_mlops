<!-- The same API with PyTorch and with ONNX Runtime: three measurements, shorter is better. -->
<script setup lang="ts">
// src: lab/cold.py, lab/onnxb.py and the size of the two environments
const ROWS = [
  { name: 'Start to first answer', t: [2.0, '2.0 s'], o: [0.61, '0.6 s'] },
  { name: 'Installed on the server', t: [810, '810 MB'], o: [160, '160 MB'] },
  { name: 'Memory in use', t: [266, '266 MB'], o: [101, '101 MB'] },
  { name: 'One ResNet-18 prediction', t: [43.5, '44 ms'], o: [24.5, '25 ms'] },
]
</script>

<template>
  <div class="rows">
    <div v-for="r in ROWS" :key="r.name" class="row">
      <div class="name">{{ r.name }}</div>
      <div class="bars">
        <div class="meter"><i :style="{ width: '78%' }" /><b>{{ r.t[1] }}</b></div>
        <div class="meter on"><i :style="{ width: `${(78 * r.o[0]) / r.t[0]}%` }" /><b>{{ r.o[1] }}</b></div>
      </div>
    </div>
    <div class="key"><span><i /> PyTorch</span><span class="on"><i /> ONNX Runtime</span></div>
  </div>
</template>

<style scoped>
.row {
  display: grid;
  grid-template-columns: 9.4rem 1fr;
  gap: 1rem;
  align-items: center;
  padding: 0.65rem 0;
  border-top: 1px solid var(--line);
}
.name {
  font-size: 1.25rem;
  font-weight: 600;
  line-height: 1.2;
}
.meter {
  display: flex;
  gap: 0.6rem;
  align-items: center;
  height: 2rem;
  white-space: nowrap;
}
.meter i {
  height: 1.6rem;
  background: var(--outline);
}
.meter b {
  font-size: 1.2rem;
}
.meter.on i,
.key .on i {
  background: var(--accent);
}
.meter.on b {
  color: var(--accent);
}
.key {
  display: flex;
  gap: 1.6rem;
  margin-top: 0.4rem;
  font-size: 1.15rem;
}
.key i {
  display: inline-block;
  width: 1rem;
  height: 1rem;
  margin-right: 0.2rem;
  background: var(--outline);
  vertical-align: -0.1rem;
}
</style>
