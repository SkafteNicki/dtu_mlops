<!-- The same demand twice: a fixed capacity you bought, and a capacity you rent by the hour. Illustrative numbers. -->
<script setup lang="ts">
const DEMAND = [30, 34, 42, 60, 48, 40, 52, 74, 58, 44, 50, 118, 196, 150, 92, 60, 46, 54, 70, 52, 40, 34]
const CAP = 104
const W = 400
const H = 236
const dx = W / DEMAND.length
const y = (v: number) => H - v
const bars = DEMAND.map((v, i) => ({ x: i * dx, v }))
</script>

<template>
  <div class="pair" role="img" aria-label="Bought capacity is idle most of the time and too small at the peak; rented capacity follows demand">
    <div v-for="mode in ['buy', 'rent']" :key="mode">
      <h3>{{ mode === 'buy' ? 'Buy servers' : 'Rent servers' }}</h3>
      <svg :viewBox="`0 0 ${W} ${H + 34}`">
        <rect v-if="mode === 'buy'" class="idle" x="0" :y="y(CAP)" :width="W" :height="CAP" />
        <template v-for="(b, i) in bars" :key="i">
          <rect class="used" :x="b.x + 1" :y="y(mode === 'buy' ? Math.min(b.v, CAP) : b.v)" :width="dx - 2" :height="mode === 'buy' ? Math.min(b.v, CAP) : b.v" />
          <rect v-if="mode === 'buy' && b.v > CAP" class="lost" :x="b.x + 1" :y="y(b.v)" :width="dx - 2" :height="b.v - CAP" />
        </template>
        <line v-if="mode === 'buy'" class="cap" x1="0" :y1="y(CAP)" :x2="W" :y2="y(CAP)" />
        <template v-if="mode === 'buy'">
          <text x="4" :y="y(CAP) - 10">what you bought</text>
          <text class="hot end" x="196" y="58">site is down</text>
          <text class="mid" x="86" y="152">idle, paid for</text>
        </template>
        <text v-else class="mid" x="100" y="118">pay for what you use</text>
        <line class="axis" x1="0" :y1="H" :x2="W" :y2="H" />
        <text class="end muted" :x="W" :y="H + 24">time →</text>
        <text class="muted" x="0" :y="H + 24">demand</text>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.pair {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2.6rem;
}
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 17px;
  font-weight: 500;
}
.used {
  fill: var(--outline);
}
.idle {
  fill: var(--line);
}
.lost {
  fill: var(--accent);
}
.cap {
  stroke: var(--ink);
  stroke-width: 2.5px;
}
.axis {
  stroke: var(--ink);
  stroke-width: 1.5px;
}
.hot {
  fill: var(--accent);
  font-weight: 700;
}
.end {
  text-anchor: end;
}
.mid {
  text-anchor: middle;
}
.muted {
  fill: var(--muted);
}
</style>
