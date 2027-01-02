<!-- "Renting computers": the old meme as a two-panel robot strip. Captions are verbatim. -->
<script setup lang="ts">
defineProps<{ lines: string[] }>()
</script>

<template>
  <div class="strip">
    <div class="panel">
      <div class="cap"><span data-visual-prop="lines.0">{{ lines[0] }}</span></div>
      <div class="bubble"><Say tail="right"><span data-visual-prop="lines.1">{{ lines[1] }}</span></Say></div>
      <svg viewBox="0 0 400 268" role="img" aria-label="A robot points at its cloud drawing; grandma robot sits with her knitting">
        <g transform="translate(-4 14) scale(0.99)"><Robot bare mood="happy" arms="point" /></g>
        <!-- grandma: the same robot in grey, with a bun, glasses, a shawl and her knitting -->
        <g transform="translate(200 14) scale(0.99)" class="grandma">
          <circle class="bun" cx="100" cy="16" r="21" />
          <circle class="bun" cx="100" cy="38" r="30" />
          <Robot bare mood="happy" arms="hold">
            <template #hold>
              <path class="needle" d="M-34,-16 L18,16 M34,-16 L-18,16" />
              <circle class="yarn" cx="0" cy="14" r="17" />
              <path class="thread" d="M-14,8 Q0,0 14,10 M-15,17 Q0,8 14,20 M-8,27 Q2,14 12,24" />
            </template>
          </Robot>
          <path class="hair" d="M46,60 Q50,30 100,30 Q150,30 154,60 Q128,42 100,42 Q72,42 46,60 z" />
          <g class="glasses"><circle cx="79" cy="77" r="17" /><circle cx="121" cy="77" r="17" /><path d="M96,77 h8" /></g>
        </g>
      </svg>
    </div>
    <div class="panel">
      <div class="cap">&nbsp;</div>
      <div class="bubble"><Say><span data-visual-prop="lines.2">{{ lines[2] }}</span></Say></div>
      <svg viewBox="0 0 400 268" role="img" aria-label="The robot, offended">
        <g transform="translate(-4 14) scale(0.99)"><Robot bare mood="angry" arms="hips" /></g>
        <text v-click class="yes" x="290" y="150">But yes.</text>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1rem;
}
.panel {
  display: flex;
  flex-direction: column;
  padding: 0.8rem 1rem 0;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
.cap {
  color: var(--muted);
  font-size: 1.1rem;
  white-space: nowrap;
  line-height: 1.3;
}
.bubble {
  display: flex;
  margin-top: 0.7rem;
}
.panel:first-child .bubble {
  justify-content: flex-end;
}
.bubble :deep(.say) {
  font-size: 1.4rem;
}
svg {
  display: block;
  width: 100%;
}
.grandma {
  --robot: var(--robot-metal);
}
.bun,
.hair {
  fill: var(--ink);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.glasses {
  fill: none;
  stroke: var(--accent);
  stroke-width: 5px;
}
.needle {
  stroke: var(--ink);
  stroke-width: 5px;
  stroke-linecap: round;
}
.yarn {
  fill: var(--accent);
  stroke: var(--robot-edge);
  stroke-width: 2px;
}
.thread {
  fill: none;
  stroke: var(--on-accent);
  stroke-width: 2px;
}
.yes {
  fill: var(--accent);
  font-family: var(--font-sans);
  font-size: 54px;
  font-weight: 700;
  text-anchor: middle;
}
</style>
