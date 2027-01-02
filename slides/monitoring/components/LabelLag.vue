<!-- How long until you know that a prediction was wrong. Logarithmic time axis, from one second to five years. -->
<script setup lang="ts">
defineProps<{ step: number }>()

const X0 = 30
const X1 = 806
const x = (s: number) => X0 + (Math.log10(s) / Math.log10(5 * 365.25 * 86400)) * (X1 - X0)
const TICKS = [
  { s: 1, t: '1 second' },
  { s: 60, t: '1 minute' },
  { s: 3600, t: '1 hour' },
  { s: 86400, t: '1 day' },
  { s: 30 * 86400, t: '1 month' },
  { s: 5 * 365.25 * 86400, t: '5 years' },
]
const CASES = [
  { s: 2, a: 'Rock?', b: 'look at it' },
  { s: 900, a: 'Bus in 15 minutes?', b: 'wait for the bus' },
  { s: 86400, a: 'Rain tomorrow?', b: 'open the curtains' },
  { s: 5 * 365.25 * 86400, a: 'Will they pay back?', b: 'wait for the last payment' },
]
</script>

<template>
  <svg class="lag" viewBox="0 0 876 176" role="img" aria-label="Time until you know whether a prediction was right: a hand sign takes two seconds, a bus 15 minutes, the weather a day, a five-year loan up to five years.">
    <line class="axis" :x1="X0" :x2="X1" y1="136" y2="136" />
    <g v-for="t in TICKS" :key="t.t">
      <line class="axis" :x1="x(t.s)" :x2="x(t.s)" y1="130" y2="142" />
      <text class="tick" :class="{ start: t.s === 1 }" :x="t.s === 1 ? 0 : x(t.s)" y="161">{{ t.t }}</text>
    </g>
    <g v-if="step > 0">
      <g v-for="(c, i) in CASES" :key="c.a" :class="{ red: i === 3 }">
        <line class="pin" :x1="x(c.s)" :x2="x(c.s)" y1="72" y2="136" />
        <circle :cx="x(c.s)" cy="136" r="10" />
        <text class="what" :class="['start', '', '', 'end'][i]" :x="[0, x(c.s), x(c.s), 876][i]" y="22">{{ c.a }}</text>
        <text class="how" :class="['start', '', '', 'end'][i]" :x="[0, x(c.s), x(c.s), 876][i]" y="50">{{ c.b }}</text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.lag {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.start {
  text-anchor: start;
}
.end {
  text-anchor: end;
}
.axis {
  stroke: var(--outline);
  stroke-width: 3px;
}
.tick,
.how {
  fill: var(--muted);
  font-size: 18px;
}
.what {
  font-size: 22px;
  font-weight: 700;
}
.pin {
  stroke: var(--outline);
  stroke-width: 2px;
}
circle {
  fill: var(--ink);
}
.red circle,
.red .what {
  fill: var(--accent);
}
.red .pin {
  stroke: var(--accent);
}
</style>
