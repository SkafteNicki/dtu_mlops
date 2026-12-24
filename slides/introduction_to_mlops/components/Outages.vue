<!-- 96 outages of one ML system at Google. Counts read off the chart in Papasian & Underwood 2020: 61 + 9 + 2 + 24. -->
<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ shown?: boolean }>()
const kind = (n: number) => (!props.shown ? '' : n <= 61 ? 'soft' : n <= 72 ? 'mix' : 'ml')
const KEY = computed(() => [
  { k: 'soft', n: 61, t: 'nothing to do with ML', s: 'a missing permission, a deploy in the wrong order' },
  { k: 'mix', n: 11, t: 'a bit of both', s: '' },
  { k: 'ml', n: 24, t: 'purely ML', s: 'wrong labels, new kinds of data' },
])
</script>

<template>
  <div class="out">
    <svg viewBox="0 0 476 352" role="img" aria-label="96 squares, one per outage">
      <rect v-for="n in 96" :key="n" :class="kind(n)" :x="1 + Math.floor((n - 1) / 8) * 40" :y="1 + ((n - 1) % 8) * 44" width="34" height="38" rx="3" />
    </svg>
    <div class="key" :class="{ hidden: !shown }">
      <div v-for="r in KEY" :key="r.k"><b :class="r.k">{{ r.n }}</b><span>{{ r.t }}<small v-if="r.s">{{ r.s }}</small></span></div>
    </div>
  </div>
</template>

<style scoped>
.out {
  display: grid;
  grid-template-columns: 1.15fr 1fr;
  gap: 2.4rem;
  align-items: center;
}
rect {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
  transition: fill 0.3s;
}
rect.soft {
  fill: var(--accent);
  stroke: var(--accent);
}
rect.mix {
  fill: var(--outline);
}
rect.ml {
  fill: var(--ink);
  stroke: var(--ink);
}
.key {
  display: grid;
  gap: 1.1rem;
}
.key > div {
  display: grid;
  grid-template-columns: 5rem 1fr;
  gap: 1rem;
  align-items: center;
  font-size: 1.5rem;
  font-weight: 600;
  line-height: 1.2;
}
.key b {
  font-size: 3.6rem;
  line-height: 1;
  text-align: right;
}
.key b.soft {
  color: var(--accent);
}
.key b.mix {
  color: var(--muted);
}
small {
  display: block;
  margin-top: 0.2rem;
  color: var(--muted);
  font-size: 1.15rem;
  font-weight: 400;
}
.hidden {
  visibility: hidden;
}
</style>
