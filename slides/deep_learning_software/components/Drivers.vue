<!-- The five drivers of the revolution. Step 1 reveals Hype, step 2 reveals Software. -->
<script setup lang="ts">
withDefaults(defineProps<{ step?: number }>(), { step: 2 })
const DRIVERS: [string, string[]][] = [
  ['Big data', ['Models can', 'generalize']],
  ['Hardware', ['Models are', 'trainable']],
  ['Deepness', ['Models are', 'complex']],
  ['Hype', ['Attracts more', 'people']],
  ['Software', ['Models are', 'easier to code']],
]
</script>

<template>
  <svg class="drivers" viewBox="0 0 877 250" role="img" aria-label="Five circles: big data, hardware, deepness, hype and software">
    <g v-for="([name, sub], i) in DRIVERS" :key="name" :transform="`translate(${86 + i * 176} 86)`" :class="{ missing: i - 2 > step, soft: i === 4 && step >= 2 }">
      <circle r="83" />
      <text v-if="i - 2 > step" class="q">?</text>
      <template v-else>
        <text class="name" y="-26">{{ name }}</text>
        <text v-for="(s, j) in sub" :key="s" :y="8 + j * 22">{{ s }}</text>
      </template>
    </g>
    <path class="brace" d="M6,188 V200 H518 V188 M534,188 V200 H870 V188" />
    <text class="under" x="262" y="225">Commonly agreed on</text>
    <text class="under" x="702" y="225">Not talked about that much</text>
  </svg>
</template>

<style scoped>
.drivers {
  display: block;
  width: 100%;
}
circle {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.missing circle {
  stroke: var(--accent);
  stroke-dasharray: 9 8;
}
.soft circle {
  fill: var(--accent);
  stroke: var(--accent);
}
.soft text {
  fill: var(--on-accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 19px;
  text-anchor: middle;
  dominant-baseline: central;
}
.name {
  font-size: 25px;
  font-weight: 700;
}
.q {
  fill: var(--accent);
  font-size: 76px;
  font-weight: 700;
}
.brace {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.under {
  font-size: 21px;
}
</style>
