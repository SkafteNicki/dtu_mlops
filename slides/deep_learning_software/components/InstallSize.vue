<!-- `uv pip install torch` in an empty environment on Linux: areas are proportional to the size on disk. -->
<template>
  <svg class="size" viewBox="0 0 400 330" role="img" aria-label="The default install takes 5.4 GB, the CPU build 0.8 GB">
    <rect class="gpu" x="2" y="2" width="282" height="282" rx="6" />
    <text class="big light" x="143" y="112">5.4 GB</text>
    <text class="light" x="143" y="156">what you get</text>
    <text class="light" x="143" y="182">if you don't ask</text>
    <rect class="cpu" x="290" y="175.5" width="108.5" height="108.5" rx="5" />
    <text class="mid" x="344" y="230">0.8 GB</text>
    <text class="under" x="143" y="310">GPU build</text>
    <text class="under" x="344" y="310">CPU build</text>
  </svg>
</template>

<style scoped>
.size {
  display: block;
  width: 100%;
}
.gpu {
  fill: var(--accent);
}
.cpu {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 3px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  text-anchor: middle;
  dominant-baseline: central;
}
.light {
  fill: var(--on-accent);
}
.big {
  font-size: 58px;
  font-weight: 700;
}
.mid {
  font-size: 27px;
  font-weight: 700;
}
.under {
  font-weight: 600;
}
</style>
