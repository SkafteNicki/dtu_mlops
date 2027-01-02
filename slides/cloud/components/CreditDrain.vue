<!-- $50 minus $0.559 per hour, from Tuesday 17:00: what is left at 17:00 each day, and when it hits zero. -->
<script setup lang="ts">
const LEFT = [
  ['Tue 17:00', 50],
  ['Wed 17:00', 36.6],
  ['Thu 17:00', 23.2],
  ['Fri 17:00', 9.8],
  ['Sat 10:24', 0],
] as const
</script>

<template>
  <div class="drain" role="img" aria-label="Credit left: 50 dollars Tuesday, 37 Wednesday, 23 Thursday, 10 Friday, zero Saturday morning">
    <div v-for="[when, left] in LEFT" :key="when">
      <div class="tank"><i :style="{ height: `${left * 2}%` }"></i></div>
      <b>${{ Math.round(left) }}</b>
      <span>{{ when }}</span>
    </div>
  </div>
</template>

<style scoped>
.drain {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 0.9rem;
  margin-bottom: 0.7rem;
}
.drain > div {
  display: grid;
  grid-template-columns: 3.2rem 1fr;
  column-gap: 0.7rem;
  align-items: center;
}
.tank {
  position: relative;
  grid-row: span 2;
  height: 5.6rem;
  border: 2px solid var(--ink);
  border-radius: 4px;
}
.tank i {
  position: absolute;
  right: 0;
  bottom: 0;
  left: 0;
  background: var(--accent);
}
b {
  align-self: end;
  font-size: 2rem;
  line-height: 1.1;
}
span {
  align-self: start;
  color: var(--muted);
  font-size: 1.05rem;
}
</style>
