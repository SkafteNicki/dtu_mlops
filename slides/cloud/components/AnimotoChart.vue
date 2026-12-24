<!-- Peak EC2 instances at Animoto, 14-18 April 2008, from Jeff Barr's post. `friday` reveals the last bar. -->
<script setup lang="ts">
defineProps<{ friday?: boolean }>()

const DAYS = [
  { day: 'Mon', users: '25,000', servers: 100, label: '50–100' },
  { day: 'Tue', users: '50,000', servers: 400, label: '400' },
  { day: 'Wed', users: '', servers: 900, label: '900' },
  { day: 'Thu', users: '250,000', servers: 0, label: '' },
  { day: 'Fri', users: '', servers: 3400, label: '3,400' },
]
const x = (i: number) => 92 + i * 104
const h = (n: number) => (n / 3400) * 330
</script>

<template>
  <svg class="chart" viewBox="0 0 600 452" role="img" aria-label="Servers per day: 50 to 100 on Monday, 400 on Tuesday, 900 on Wednesday, 3,400 on Friday">
    <line class="axis" x1="84" y1="384" x2="600" y2="384" />
    <text class="row" x="0" y="412">day</text>
    <text class="row" x="0" y="443">users</text>
    <g v-for="(d, i) in DAYS" :key="d.day">
      <template v-if="d.day !== 'Fri' || friday">
        <rect v-if="d.servers" :class="{ hot: d.day === 'Fri' }" :x="x(i)" :y="384 - h(d.servers)" width="78" :height="h(d.servers)" />
        <text v-if="!d.servers" class="users" :x="x(i) + 39" y="373">not told</text>
        <text class="value" :class="{ hot: d.day === 'Fri' }" :x="x(i) + 39" :y="373 - h(d.servers)">{{ d.label }}</text>
      </template>
      <template v-else>
        <rect class="unknown" :x="x(i)" y="54" width="78" height="330" />
        <text class="ask" :x="x(i) + 39" y="242">?</text>
      </template>
      <text class="day" :x="x(i) + 39" y="412">{{ d.day }}</text>
      <text class="users" :x="x(i) + 39" y="443">{{ d.users }}</text>
    </g>
    <text class="row" x="0" y="368">servers</text>
  </svg>
</template>

<style scoped>
.chart {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  text-anchor: middle;
}
rect {
  fill: var(--outline);
}
rect.hot {
  fill: var(--accent);
}
.unknown {
  fill: none;
  stroke: var(--accent);
  stroke-width: 2px;
  stroke-dasharray: 7 6;
}
.axis {
  stroke: var(--ink);
  stroke-width: 2px;
}
.row {
  fill: var(--muted);
  text-anchor: start;
}
.users {
  fill: var(--muted);
}
.value {
  font-size: 25px;
  font-weight: 700;
}
.value.hot {
  fill: var(--accent);
  font-size: 36px;
}
.ask {
  fill: var(--accent);
  font-size: 84px;
  font-weight: 700;
}
</style>
