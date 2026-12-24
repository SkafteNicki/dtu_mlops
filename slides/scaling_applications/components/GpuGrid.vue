<!-- The question in pictures: one GPU against 256 of them. -->
<template>
  <svg class="gpus" viewBox="0 0 877 290" role="img" aria-label="One GPU on the left, 256 GPUs on the right">
    <g v-for="c in [{ x: 40, n: 1 }, { x: 229, n: 256 }]" :key="c.n" :transform="`translate(${c.x} 0)`">
      <rect v-for="i in c.n" :key="i" :class="{ hl: c.n > 1 }" :x="((i - 1) % 32) * 20" :y="(c.n > 1 ? 4 : 144) + Math.floor((i - 1) / 32) * 20" width="15" height="15" rx="2" />
    </g>
    <text x="48" y="200">1 GPU</text><text x="546" y="200">256 GPUs</text>
    <text class="s" x="48" y="234">€</text><text class="s" x="546" y="234">256 × €</text>
    <text class="s" x="438" y="276">The PyTorch team tried it, in 2020.</text>
  </svg>
</template>

<style scoped>
.gpus {
  display: block;
  width: 100%;
}
rect {
  fill: var(--ink);
}
.hl {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 26px;
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: central;
}
.s {
  fill: var(--muted);
  font-weight: 400;
}
</style>
