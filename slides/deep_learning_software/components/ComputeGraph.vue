<!-- loss = (x*w + b - y)^2 with x=2, w=3, b=1, y=5. Step 1 adds the backward pass; numbers checked with autograd. -->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 1 })
const id = Math.random().toString(36).slice(2)
</script>

<template>
  <svg class="graph" viewBox="0 0 716 262" role="img" aria-label="Forward: x times w is 6, plus b is 7, minus y squared is loss 4. Backward: gradient of w is 8 and of b is 4.">
    <defs>
      <marker v-for="k in ['f', 'b']" :id="`${k}-${id}`" :key="k" :class="k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M0,0 L10,5 L0,10 z" />
      </marker>
    </defs>
    <g class="fwd" :style="{ '--m': `url(#f-${id})` }">
      <path d="M78,42 L170,98" /> <path d="M78,166 L170,122" />
      <path d="M234,110 H330" /> <path d="M288,208 L342,144" />
      <path d="M396,110 H496" /> <path d="M450,208 L506,144" />
      <path d="M566,110 H640" />
    </g>
    <g class="back" :class="{ off: step < 1 }" :style="{ '--m': `url(#b-${id})` }">
      <path d="M646,130 H574" /><text x="610" y="152">1</text>
      <path d="M494,130 H404" /><text x="449" y="152">4</text>
      <path d="M330,130 H242" /><text x="286" y="152">4</text>
      <path d="M358,150 L302,218" /><text x="350" y="194">4</text>
      <path d="M180,138 L88,182" /><text x="146" y="176">8</text>
    </g>
    <g class="leaf"><circle cx="50" cy="28" r="27" /><text x="50" y="28">x = 2</text></g>
    <g class="leaf param"><circle cx="50" cy="184" r="30" /><text x="50" y="184">w = 3</text></g>
    <g class="leaf param"><circle cx="272" cy="230" r="30" /><text x="272" y="230">b = 1</text></g>
    <g class="leaf"><circle cx="436" cy="230" r="27" /><text x="436" y="230">y = 5</text></g>
    <g class="op"><circle cx="203" cy="112" r="31" /><text x="203" y="112">×</text></g>
    <g class="op"><circle cx="365" cy="112" r="31" /><text x="365" y="112">+</text></g>
    <g class="op"><circle cx="533" cy="112" r="36" /><text class="sq" x="533" y="112">(·−y)²</text></g>
    <g class="leaf loss"><circle cx="680" cy="112" r="35" /><text x="680" y="104">loss</text><text x="680" y="124">4</text></g>
    <text class="val" x="282" y="92">6</text>
    <text class="val" x="446" y="92">7</text>
    <text class="grad" :class="{ off: step < 1 }" x="50" y="236">grad 8</text>
    <text class="grad left" :class="{ off: step < 1 }" x="312" y="238">grad 4</text>
  </svg>
</template>

<style scoped>
.graph {
  display: block;
  width: 100%;
}
.fwd path,
.back path {
  fill: none;
  stroke: var(--robot-metal);
  stroke-width: 2.5px;
  marker-end: var(--m);
}
.back path {
  stroke: var(--accent);
  stroke-width: 3px;
}
marker.f path {
  fill: var(--robot-metal);
}
marker.b path {
  fill: var(--accent);
}
circle {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.param circle {
  stroke: var(--ink);
  stroke-width: 3.5px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 19px;
  font-weight: 600;
  text-anchor: middle;
  dominant-baseline: central;
}
.op text {
  font-size: 32px;
}
.op .sq {
  font-size: 21px;
}
.val {
  fill: var(--muted);
}
.back text,
.grad {
  fill: var(--accent);
  font-size: 20px;
  font-weight: 700;
}
.left {
  text-anchor: start;
}
.back,
.grad {
  transition: opacity 0.3s;
}
.off {
  opacity: 0;
}
</style>
