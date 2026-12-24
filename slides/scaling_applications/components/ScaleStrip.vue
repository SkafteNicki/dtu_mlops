<!-- Three panels: a model that gets pruned. The numbers on the scale are file sizes of our own model. -->
<script setup lang="ts">
defineProps<{ step: number }>()
// src: lab/bits.py, seed 1: torch.save of the state dict, 0% / 80% zeros dense / 80% zeros as sparse tensors
const P = [
  { mood: 'worried', arms: 'down', kb: 378, say: 'My file is too big.' },
  { mood: 'smug', arms: 'hips', kb: 378, say: 'I set 80% of my weights to zero!' },
  { mood: 'dead', arms: 'shrug', kb: 674, say: 'So I only store the ones I kept.' },
]
</script>

<template>
  <div class="strip">
    <div v-for="(p, i) in P" :key="i" class="panel" :class="{ hid: i > step, hl: i === 2 }">
      <Say class="line">{{ p.say }}</Say>
      <svg viewBox="0 0 260 270" role="img" :aria-label="`The robot on a scale that shows ${p.kb} kilobytes`">
        <g transform="translate(40 0) scale(0.9)"><Robot bare :mood="p.mood" :arms="p.arms" /></g>
        <path class="plate" d="M30,218 H230 L246,262 H14 Z" />
        <rect class="lcd" x="76" y="226" width="108" height="30" rx="4" />
        <text x="130" y="242">{{ p.kb }} kB</text>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
}
.panel {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 0.8rem 0.8rem 0.6rem;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
.hl {
  border-color: var(--accent);
}
.hid {
  visibility: hidden;
}
.line {
  display: grid;
  align-content: center;
  min-height: 3.9rem;
  font-size: 1.2rem !important;
}
svg {
  height: 12.6rem;
  overflow: visible;
}
.plate {
  fill: var(--outline);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.lcd {
  fill: #dfe8d2; /* encoding: a display */
}
text {
  fill: #1a1718; /* encoding: digits on a display */
  font-family: var(--font-mono);
  font-size: 22px;
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: central;
}
</style>
