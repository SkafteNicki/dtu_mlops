<!-- Three-panel strip: the model answers rock to everything, and the third time it is right. -->
<script setup lang="ts">
defineProps<{ lines: string[] }>()
const PANELS = [
  { kind: 'paper', mood: 'happy' },
  { kind: 'scissors', mood: 'smug' },
  { kind: 'rock', mood: 'love' },
]
</script>

<template>
  <div class="strip">
    <div v-for="(p, i) in PANELS" :key="p.kind" class="panel">
      <Say><span :data-visual-prop="`lines.${i}`">{{ lines[i] }}</span></Say>
      <svg viewBox="0 0 330 262" role="img" :aria-label="`The robot sees ${p.kind} and says: ${lines[i]}`">
        <g transform="translate(-14 6) scale(1.02)"><Robot bare :mood="p.mood" arms="point" badge="99.7%" /></g>
        <g transform="translate(204 44) scale(1.24)"><Hand bare :kind="p.kind" /></g>
        <text x="266" y="240">{{ p.kind }}</text>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.8rem;
}
.panel {
  padding: 0.8rem 0.8rem 0;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
.panel :deep(.say) {
  font-size: 1.3rem;
  white-space: nowrap;
}
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 22px;
  text-anchor: middle;
}
</style>
