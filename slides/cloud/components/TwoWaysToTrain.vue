<!-- The same one-hour training run on a VM you manage and as a custom job. Everything drawn as a bar is on the bill. -->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 1 })
</script>

<template>
  <svg class="ways" viewBox="0 0 880 304" role="img" aria-label="On a VM you pay for setup, training and idle time until you delete it; a custom job stops when training stops">
    <text class="name" x="0" y="22">Compute Engine VM</text>
    <g transform="translate(0 38)">
      <rect class="work" x="0" width="200" height="68" />
      <text x="100" y="29">you: SSH in,</text>
      <text x="100" y="53">clone, install</text>
      <rect class="train" x="204" width="196" height="68" />
      <text class="dark" x="302" y="42">train</text>
      <rect class="idle" x="404" width="396" height="68" />
      <text class="on" x="602" y="42">idle, until you remember</text>
      <text class="note" x="0" y="94">you create it</text>
      <text class="note end" x="880" y="94">you delete it</text>
      <path class="cont" d="M808,34 h60 m-10,-9 l10,9 l-10,9" />
    </g>
    <g v-if="step >= 1">
      <text class="name" x="0" y="190">Vertex AI custom job</text>
      <g transform="translate(0 204)">
        <rect class="work" x="0" width="200" height="68" />
        <text x="100" y="29">starts a VM,</text>
        <text x="100" y="53">loads your image</text>
        <rect class="train" x="204" width="196" height="68" />
        <text class="dark" x="302" y="42">train</text>
        <text class="gone" x="420" y="42">VM is gone, nothing left to pay for</text>
        <text class="note" x="0" y="94">you submit one command</text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.ways {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  font-weight: 500;
  text-anchor: middle;
}
.name {
  font-size: 25px;
  font-weight: 600;
  text-anchor: start;
}
.note {
  fill: var(--muted);
  font-size: 19px;
  text-anchor: start;
}
.end {
  text-anchor: end;
}
.gone {
  text-anchor: start;
}
.work {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.train {
  fill: var(--ink);
}
.dark {
  fill: var(--paper);
  font-size: 24px;
  font-weight: 700;
}
.idle {
  fill: var(--accent);
}
.on {
  fill: var(--on-accent);
  font-size: 24px;
  font-weight: 600;
}
.cont {
  fill: none;
  stroke: var(--accent);
  stroke-width: 4px;
}
</style>
