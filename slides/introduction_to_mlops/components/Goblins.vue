<!-- OpenAI, 29 April 2026: "Nerdy" was 2.5% of ChatGPT responses and 66.7% of all "goblin" mentions. -->
<script setup lang="ts">
defineProps<{ lines: string[] }>()
</script>

<template>
  <div class="gob">
    <div>
      <div class="say"><Say tail="right"><span data-visual-prop="lines.0">{{ lines[0] }}</span></Say></div>
      <svg viewBox="0 0 300 250" role="img" aria-label="The course robot as a goblin, with pointy ears and fangs">
        <g transform="translate(50 0)" class="goblin">
          <path class="ears" d="M46,62 L-34,34 Q-14,88 46,98 z M154,62 L234,34 Q214,88 154,98 z" />
          <Robot bare mood="smug" arms="shrug" />
          <path class="fang" d="M88,103 l4,11 l5,-10 z M108,104 l5,10 l4,-13 z" />
        </g>
      </svg>
    </div>
    <div>
      <div class="lbl"><span data-visual-prop="lines.1">{{ lines[1] }}</span></div>
      <div class="bar"><i style="width: 2.5%" /><b>2.5%</b></div>
      <div class="lbl"><span data-visual-prop="lines.2">{{ lines[2] }}</span></div>
      <div class="bar hl"><i style="width: 66.7%" /><b>66.7%</b></div>
      <slot />
    </div>
  </div>
</template>

<style scoped>
.gob {
  display: grid;
  grid-template-columns: 1fr 1.45fr;
  gap: 2.4rem;
  align-items: center;
}
.say {
  text-align: center;
}
.say :deep(.say) {
  font-size: 1.3rem;
}
.say :deep(.say)::after {
  right: calc(50% - 9px);
  transform: rotate(45deg);
}
svg {
  display: block;
  height: 268px;
  margin: 0 auto;
}
.goblin {
  --robot: #5f9e3f; /* encoding: goblin green */
}
.ears {
  fill: #5f9e3f; /* encoding: goblin green */
  stroke: var(--robot-edge);
  stroke-width: 4px;
  stroke-linejoin: round;
}
.fang {
  fill: #ffffff; /* encoding: teeth */
}
.lbl {
  font-size: 1.3rem;
}
.bar {
  display: flex;
  gap: 0.8rem;
  align-items: center;
  height: 3rem;
  margin: 0.2rem 0 1rem;
}
.bar i {
  display: block;
  height: 100%;
  background: var(--outline);
}
.bar b {
  font-size: 2.3rem;
}
.hl i {
  background: var(--accent);
}
.hl b {
  color: var(--accent);
}
</style>
