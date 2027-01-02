<!-- "Of course you can pass without studying. In your imagination." as a two-panel robot strip. -->
<script setup lang="ts">
defineProps<{ lines: string[] }>()
</script>

<template>
  <div class="strip">
    <div class="panel">
      <Say><span data-visual-prop="lines.0">{{ lines[0] }}</span></Say>
      <svg viewBox="0 0 230 214" role="img" aria-label="A confident robot"><g transform="translate(22 2) scale(0.88)"><Robot bare mood="smug" arms="point" /></g></svg>
    </div>
    <div class="panel">
      <svg viewBox="0 0 230 270" role="img" aria-label="The same robot, asleep, dreams about a diploma">
        <path class="cloud" d="M44,106 C6,104 4,58 38,54 C36,22 82,8 102,30 C124,2 172,10 178,40 C216,38 226,92 188,102 C168,122 72,120 44,106 Z" />
        <circle class="cloud" cx="66" cy="126" r="7" />
        <circle class="cloud" cx="78" cy="143" r="4.500" />
        <rect class="page" x="64" y="32" width="102" height="66" rx="3" />
        <text class="dip" x="115" y="55">PASSED</text>
        <path class="line" d="M78,70 H128 M78,82 H118" />
        <circle class="seal" cx="146" cy="78" r="9" />
        <g transform="translate(58 124) scale(0.56)"><Robot bare mood="asleep" /></g>
      </svg>
      <div class="punch"><span data-visual-prop="lines.1">{{ lines[1] }}</span></div>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.8rem;
}
.panel {
  display: flex;
  flex-direction: column;
  height: 19.2rem;
  padding: 0.7rem 0.7rem 0;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
svg {
  display: block;
  width: 100%;
  min-height: 0;
  flex: 1;
}
.cloud {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
}
.page {
  fill: var(--ink);
}
.dip {
  fill: var(--paper);
  font-family: var(--font-sans);
  font-size: 19px;
  font-weight: 700;
  text-anchor: middle;
}
.line {
  stroke: var(--paper);
  stroke-width: 3px;
}
.seal {
  fill: var(--accent);
}
.punch {
  padding: 0.3rem 0 0.5rem;
  color: var(--accent);
  font-size: 1.25rem;
  font-weight: 700;
  white-space: nowrap;
  text-align: center;
}
</style>
