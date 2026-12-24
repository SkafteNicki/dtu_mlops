<!-- The scales: talking (communication overhead) against working (device utilization). `tilt` > 0 lets talking win. -->
<script setup lang="ts">
withDefaults(defineProps<{ tilt?: number }>(), { tilt: 12 })
</script>

<template>
  <svg class="scales" viewBox="-30 0 440 290" role="img" aria-label="Old-fashioned scales. Communication weighs more than work.">
    <path class="post" d="M190,48 V262 M145,266 H235" />
    <g :transform="`rotate(${-tilt} 190 52)`"><path class="beam" d="M60,52 H320" /></g>
    <circle class="pin" cx="190" cy="52" r="9" />
    <g v-for="(s, i) in [{ x: 63, y: 52 + tilt * 2.2, t: 'talking', sub: 'pack and send' }, { x: 317, y: 52 - tilt * 2.2, t: 'working', sub: 'the actual job' }]" :key="i" :transform="`translate(${s.x} ${s.y})`">
      <path class="rope" d="M0,0 L-52,96 M0,0 L52,96" />
      <path class="pan" :class="{ hl: !i }" d="M-62,96 H62 Q52,136 0,136 Q-52,136 -62,96 Z" />
      <text class="t" y="162" :class="{ on: !i }">{{ s.t }}</text>
      <text class="s" y="188">{{ s.sub }}</text>
    </g>
  </svg>
</template>

<style scoped>
.scales {
  display: block;
  width: 100%;
}
.post,
.beam {
  stroke: var(--ink);
  stroke-width: 7px;
  stroke-linecap: round;
}
.pin {
  fill: var(--ink);
}
.rope {
  stroke: var(--outline);
  stroke-width: 3px;
}
.pan {
  fill: var(--outline);
}
.pan.hl {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.t {
  font-size: 25px;
  font-weight: 700;
}
.on {
  fill: var(--accent);
}
.s {
  font-size: 19px;
}
</style>
