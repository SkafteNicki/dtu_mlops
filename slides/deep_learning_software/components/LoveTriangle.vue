<!-- The framework love triangle, as an original robot strip. Logos are on the chests so nobody gets confused. -->
<script setup lang="ts">
defineProps<{ lines: string[] }>()
</script>

<template>
  <div class="strip">
    <div class="panel">
      <Say><span data-visual-prop="lines.0">{{ lines[0] }}</span></Say>
      <svg viewBox="0 0 270 262" role="img" aria-label="The robot is in love with PyTorch">
        <g transform="translate(-2 40) scale(0.78)" class="me"><Robot bare mood="love" arms="point" /></g>
        <g transform="translate(118 40) scale(0.78)" class="pt">
          <Robot bare mood="happy" arms="down" /><rect class="plate" x="78" y="146" width="44" height="48" rx="6" />
          <logos-pytorch-icon x="85" y="151" width="30" height="38" />
        </g>
        <text class="who" x="196" y="252">PyTorch</text>
      </svg>
    </div>
    <div class="panel">
      <Say tail="right" shout><span data-visual-prop="lines.1">{{ lines[1] }}</span></Say>
      <svg viewBox="0 0 270 262" role="img" aria-label="TensorFlow walks in, the robot sweats">
        <g transform="translate(-2 40) scale(0.78)" class="me"><Robot bare mood="worried" arms="shrug" /></g>
        <g transform="translate(118 40) scale(0.78)" class="tf">
          <Robot bare mood="angry" arms="hips" /><rect class="plate" x="78" y="146" width="44" height="48" rx="6" />
          <logos-tensorflow x="83" y="152" width="34" height="36" />
        </g>
        <text class="who" x="196" y="252">TensorFlow</text>
      </svg>
    </div>
    <div class="panel">
      <Say tail="right"><span data-visual-prop="lines.2">{{ lines[2] }}</span></Say>
      <svg viewBox="0 0 270 262" role="img" aria-label="JAX shows up as well">
        <g transform="translate(-2 40) scale(0.78)" class="me"><Robot bare mood="surprised" arms="up" /></g>
        <g transform="translate(118 40) scale(0.78)" class="jx">
          <Robot bare mood="smug" arms="hips" /><rect class="plate" x="70" y="146" width="60" height="48" rx="6" />
          <logos-jax x="74" y="154" width="52" height="32" />
        </g>
        <text class="who" x="196" y="252">JAX</text>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.9rem;
}
.panel {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 0.9rem 0.6rem 0.5rem;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
.panel :deep(.say) {
  font-size: 1.32rem;
  white-space: nowrap;
}
svg {
  display: block;
  width: 100%;
}
.plate {
  fill: #ffffff; /* encoding: white plate behind a brand logo */
}
.me {
  --robot: var(--robot-metal);
}
.pt {
  --robot: #ee4c2c; /* encoding: PyTorch brand colour */
}
.tf {
  --robot: #ff9100; /* encoding: TensorFlow brand colour */
}
.jx {
  --robot: #7e57c2; /* encoding: JAX brand colour */
}
.who {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 23px;
  font-weight: 700;
  text-anchor: middle;
}
</style>
