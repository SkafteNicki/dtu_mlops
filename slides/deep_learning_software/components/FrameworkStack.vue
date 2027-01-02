<!-- High-level frameworks, on top of the framework they are built on. -->
<template>
  <svg class="stack" viewBox="0 0 877 190" role="img" aria-label="Keras 3 spans JAX, PyTorch and TensorFlow. Flax sits on JAX. Lightning, Hugging Face and fast.ai sit on PyTorch.">
    <g class="box"><rect x="1" y="1" width="875" height="42" /><simple-icons-keras x="394" y="12" width="20" height="20" /><text x="456" y="23">Keras 3</text></g>
    <g class="box hot"><rect x="1" y="54" width="168" height="62" /><simple-icons-lightning x="18" y="74" width="22" height="22" /><text x="100" y="86">Lightning</text></g>
    <g class="box"><rect x="179" y="54" width="178" height="62" /><text x="268" y="86">🤗 Hugging Face</text></g>
    <g class="box"><rect x="367" y="54" width="120" height="62" /><text x="427" y="86">fast.ai</text></g>
    <g class="box"><rect x="507" y="54" width="170" height="62" /><text x="592" y="86">Flax</text></g>
    <g class="base"><rect x="1" y="127" width="486" height="62" /><logos-pytorch-icon x="176" y="141" width="28" height="34" /><text x="258" y="159">PyTorch</text></g>
    <g class="base"><rect x="507" y="127" width="170" height="62" /><logos-jax x="534" y="145" width="44" height="26" /><text x="612" y="159">JAX</text></g>
    <g class="base"><rect x="697" y="127" width="179" height="62" /><logos-tensorflow x="712" y="142" width="30" height="32" /><text x="806" y="159">TensorFlow</text></g>
  </svg>
</template>

<style scoped>
.stack {
  display: block;
  width: 100%;
}
rect {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.base rect {
  fill: var(--paper);
  stroke: var(--ink);
}
.box {
  color: var(--ink);
}
.hot {
  color: var(--on-accent);
}
.hot rect {
  fill: var(--accent);
  stroke: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
  font-weight: 600;
  text-anchor: middle;
  dominant-baseline: central;
}
.hot text {
  fill: var(--on-accent);
}
</style>
