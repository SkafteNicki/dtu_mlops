<!-- A row of people finds its average: the sum goes right, the average comes back. Step 0: open tabs, 1: sums, 2: average. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const H = [17, 5, 38, 4, 11]
const SUM = [17, 22, 60, 64, 75]
const X = (i: number) => 88 + i * 175
</script>

<template>
  <svg class="row" viewBox="0 0 877 276" role="img" aria-label="Five people in a row have 17, 5, 38, 4 and 11 tabs open. The sum 17, 22, 60, 64, 75 is passed to the right. The average, 15, is passed back.">
    <defs>
      <marker id="sl-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <g v-for="(h, i) in H" :key="i" :transform="`translate(${X(i)} 0)`">
      <circle class="person" cx="0" cy="98" r="30" />
      <path class="person" d="M-52,204 V186 Q-52,138 0,138 Q52,138 52,186 V204 Z" />
      <circle class="eye" cx="-10" cy="95" r="4" /><circle class="eye" cx="10" cy="95" r="4" />
      <path class="mouth" :d="h < 15 ? 'M-10,107 Q0,116 10,107' : 'M-9,111 H9'" />
      <text class="h" x="0" y="180">{{ h }}</text>
    </g>
    <g :class="{ hid: step < 1 }">
      <g v-for="i in 4" :key="i">
        <path class="arc" :d="`M${X(i - 1) + 26},56 Q${X(i - 1) + 88},8 ${X(i) - 24},56`" marker-end="url(#sl-r)" />
        <text class="sum" :x="X(i - 1) + 88" y="12">{{ SUM[i - 1] }}</text>
      </g>
      <text class="sum" x="836" y="30">75 / 5</text>
    </g>
    <g :class="{ hid: step < 2 }">
      <g v-for="i in 4" :key="i">
        <path class="arc" :d="`M${X(i) - 24},214 Q${X(i - 1) + 88},252 ${X(i - 1) + 26},214`" marker-end="url(#sl-r)" />
      </g>
      <text v-for="(h, i) in H" :key="h" class="avg" :x="X(i)" y="254">15</text>
    </g>
  </svg>
</template>

<style scoped>
.row {
  display: block;
  width: 100%;
}
.hid {
  visibility: hidden;
}
.person {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 3px;
}
.eye {
  fill: var(--ink);
}
.mouth {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linecap: round;
}
.arc {
  fill: none;
  stroke: var(--accent);
  stroke-width: 4px;
}
marker path {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.h {
  font-size: 32px;
  font-weight: 700;
}
.sum {
  fill: var(--accent);
  font-size: 27px;
  font-weight: 700;
}
.avg {
  fill: var(--accent);
  font-size: 32px;
  font-weight: 700;
}
</style>
