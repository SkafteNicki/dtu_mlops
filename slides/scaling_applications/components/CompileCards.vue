<!-- One line, three results: torch.compile on our model, on ResNet-18 and on our old GPU. -->
<script setup lang="ts">
// src: lab/ccpu.py cnn 32 (50 to 60 ms, 15 to 16 ms, first call 16.6 s) and resnet18 1 (39 to 42 ms, 47 to 48 ms, first call 27.5 s); lab/gpu.py
</script>

<template>
  <div class="cards">
    <div class="card">
      <div class="on">Our small model<br /><span>CPU, answering 32 photos</span></div>
      <div class="res"><b>3× faster</b>after a first call of 17 seconds</div>
    </div>
    <div class="card">
      <div class="on">ResNet-18<br /><span>CPU, answering one photo</span></div>
      <div class="res"><b>15% slower</b>after a first call of 28 seconds</div>
    </div>
    <div class="card hl">
      <div class="on">Either of them<br /><span>on our GPU from 2016</span></div>
      <div class="res"><code>GPUTooOldForTriton: Found NVIDIA GeForce GTX 1060 which is too old to be supported</code></div>
    </div>
  </div>
</template>

<style scoped>
.cards {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
}
.card {
  padding: 1rem 1.1rem;
  border: 2px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.on {
  font-size: 1.5rem;
  font-weight: 700;
  line-height: 1.3;
}
.on span {
  color: var(--muted);
  font-size: 1.1rem;
  font-weight: 400;
}
.res {
  height: 7.4rem;
  margin-top: 1.1rem;
  font-size: 1.15rem;
}
.res b {
  display: block;
  font-size: 2.3rem;
  line-height: 1.3;
}
.hl b,
.hl code {
  color: var(--accent) !important;
}
.res code {
  padding: 0 !important;
  font-size: 1.05rem !important;
  line-height: 1.5;
}
</style>
