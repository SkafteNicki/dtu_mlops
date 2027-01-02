<!-- Sensitivity for referable diabetic retinopathy: 0.74 (human graders) and 0.97 (model), as 100 photos each. -->
<script setup lang="ts">
const GROUPS = [
  { who: 'People', found: 74, verb: 'find' },
  { who: 'The model', found: 97, verb: 'finds', hl: true },
]
</script>

<template>
  <div class="two">
    <div v-for="g in GROUPS" :key="g.who">
      <div class="head"><b>{{ g.who }}</b> {{ g.verb }} <b :class="{ hot: g.hl }">{{ g.found }}</b>, {{ 100 - g.found }} missed</div>
      <svg viewBox="0 0 400 278" role="img" :aria-label="`${g.who}: ${g.found} of 100 found`">
        <g v-for="n in 100" :key="n" :transform="`translate(${20 + ((n - 1) % 10) * 40} ${14 + Math.floor((n - 1) / 10) * 28})`" :class="n <= g.found ? 'found' : 'missed'">
          <path d="M-16,0 Q0,-21 16,0 Q0,21 -16,0 z" />
          <circle v-if="n <= g.found" r="5" />
          <path v-else class="cross" d="M-11,-11 L11,11" />
        </g>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.two {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2.6rem;
}
.head {
  margin-bottom: 0.2rem;
  font-size: 1.6rem;
}
.head b {
  font-size: 1.9rem;
}
.hot {
  color: var(--accent);
}
.found path {
  fill: var(--ink);
}
.found circle {
  fill: var(--paper);
}
.missed path {
  fill: none;
  stroke: var(--accent);
  stroke-width: 2.2px;
}
.missed .cross {
  stroke-width: 2.6px;
  stroke-linecap: round;
}
</style>
