<!-- Training speed of ResNet-18 in three number formats on an old GPU. The names stay hidden until the room has matched them. -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
// src: lab/fair.py round 1 and lab/cool2.py, bursts at full clock: 138, 145 and 549 ms for 32 photos
const R = [
  { n: 'FP16', v: 230, gb: '0.5 GB' },
  { n: 'FP32', v: 220, gb: '0.8 GB' },
  { n: 'bfloat16', v: 58, gb: '0.5 GB' },
]
</script>

<template>
  <div class="formats">
    <div class="head">photos per second, ResNet-18</div>
    <div v-for="(r, i) in R" :key="r.n" class="row">
      <span class="name" :class="{ hl: shown && i === 2 }">{{ shown ? r.n : '?' }}</span>
      <span class="cell"><i :class="{ hl: i === 2 && shown }" :style="{ width: `${(r.v / 230) * 76}%` }" /><b>{{ r.v }}</b></span>
    </div>
  </div>
</template>

<style scoped>
.head {
  margin-bottom: 0.5rem;
  color: var(--muted);
  font-size: 1.15rem;
}
.row {
  display: grid;
  grid-template-columns: 7.2rem 1fr;
  align-items: center;
  height: 3.7rem;
}
.name {
  font-size: 1.6rem;
  font-weight: 700;
}
.cell {
  display: flex;
  gap: 0.8rem;
  align-items: center;
}
.cell i {
  height: 2.6rem;
  background: var(--outline);
}
.cell b {
  font-size: 1.8rem;
}
.cell .hl {
  background: var(--accent);
}
.name.hl {
  color: var(--accent);
}
</style>
