<!-- Same script, seed 42, one thing changed at a time. Our own runs, 24 December 2026. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const ROWS = [
  { what: 'run it again', acc: '90.6%', sha: '826665d69f', same: true },
  { what: 'PyTorch 2.9.1', acc: '90.6%', sha: '826665d69f', same: true },
  { what: 'PyTorch 2.5.1', acc: '81.2%', sha: '30449932f6', same: false },
  { what: 'on the GPU', acc: '76.1%', sha: '4dc7c085bd', same: false },
  { what: 'on the GPU, again', acc: '75.8%', sha: 'f0c796b190', same: false },
]
</script>

<template>
  <div class="tab">
    <div class="r head"><span>one change</span><span>accuracy</span><span>fingerprint of the weights</span><span>same?</span></div>
    <div class="r base"><span>seed 42, on the CPU</span><span>90.6%</span><code>826665d69f</code><span /></div>
    <div v-for="(r, i) in ROWS" :key="r.what" class="r" :class="{ off: step < 1 }">
      <span>{{ r.what }}</span><span>{{ r.acc }}</span><code>{{ r.sha }}</code><span class="mark" :class="{ no: !r.same }">{{ r.same ? '✓' : '✗' }}</span>
    </div>
  </div>
</template>

<style scoped>
.r { display: grid; grid-template-columns: 1.5fr 0.7fr 1.2fr 4rem; align-items: center; height: 2.95rem; border-top: 1px solid var(--line); font-size: 1.4rem; }
.off > :not(:first-child) { opacity: 0; }
.head { height: 2.2rem; border: 0; color: var(--muted); font-size: 1.05rem; }
.r code { background: none !important; }
.base { background: var(--surface); }
.r > :first-child { padding-left: 0.8rem; font-weight: 600; }
.mark { font-size: 1.7rem; font-weight: 700; }
.no { color: var(--accent); }
</style>
