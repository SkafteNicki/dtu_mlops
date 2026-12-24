<!-- Speed-up of ResNet-50 on many GPUs, two published results: how much of what you paid for did you get? -->
<script setup lang="ts">
// src: Li et al. 2020 section 5.3: 256 GPUs, 128x. Goyal et al. 2017: 8 to 256 GPUs, 29 hours to 1 hour
const R = [
  { who: 'PyTorch team, 2020', set: 'from 1 to 256 GPUs, in a shared cluster', paid: '256× the GPUs', got: '128× faster', share: 0.5 },
  { who: 'Facebook, 2017', set: 'from 8 to 256 GPUs', paid: '32× the GPUs', got: '29× faster', share: 29 / 32 },
]
</script>

<template>
  <div class="many">
    <div v-for="r in R" :key="r.who">
      <div class="who"><b>{{ r.who }}</b> {{ r.set }}</div>
      <div class="bar"><i :style="{ width: `${r.share * 100}%` }"><b>{{ r.got }}</b></i><span>{{ r.paid }}</span></div>
    </div>
  </div>
</template>

<style scoped>
.many {
  display: grid;
  gap: 1.1rem;
}
.who {
  margin-bottom: 0.25rem;
  font-size: 1.25rem;
}
.who b {
  margin-right: 0.4rem;
}
.bar {
  position: relative;
  height: 3.6rem;
  border: 2px solid var(--outline);
}
.bar i {
  display: flex;
  align-items: center;
  height: 100%;
  padding-left: 1rem;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 1.7rem;
  font-style: normal;
}
.bar span {
  position: absolute;
  top: -2rem;
  right: 0;
  font-size: 1.15rem;
}
</style>
