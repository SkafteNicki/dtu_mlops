<!-- Three attempts to redo published work. One square = 1% of what was tried. -->
<script setup lang="ts">
const ROWS = [
  { n: 11, big: '11%', what: 'Cancer research', sub: '6 of 53 landmark papers [2]' },
  { n: 64, big: '64%', what: 'Machine learning', sub: '162 of 255 papers, without the authors’ code [3]' },
  { n: 4, big: '4%', what: 'Jupyter notebooks', sub: '863,878 from GitHub: same output as saved [4]' },
]
defineProps<{ step: number }>()
</script>

<template>
  <div class="rows">
    <div v-for="(r, i) in ROWS" :key="r.what" class="row">
      <div class="words">
        <div class="what">{{ r.what }}</div>
        <div class="sub">{{ r.sub }}</div>
      </div>
      <svg viewBox="0 0 420 88" role="img" :aria-label="`${r.big} reproduced`">
        <g v-for="k in 100" :key="k">
          <rect :class="{ on: step > i && k <= r.n }" :x="Math.floor((k - 1) / 4) * 16.8" :y="((k - 1) % 4) * 22" width="13.6" height="18.8" rx="2" />
        </g>
      </svg>
      <div class="num" :class="{ hidden: step <= i }">{{ r.big }}</div>
    </div>
  </div>
</template>

<style scoped>
.rows { display: grid; gap: 1.5rem; }
.row { display: grid; grid-template-columns: 17.5rem 1fr 7.2rem; gap: 1.4rem; align-items: center; }
.what { font-size: 1.55rem; font-weight: 600; line-height: 1.2; }
.sub { color: var(--muted); font-size: 1.08rem; line-height: 1.3; }
rect { fill: var(--surface); stroke: var(--outline); stroke-width: 1.2px; transition: all 0.4s; }
.on { fill: var(--accent); stroke: var(--accent); }
.num { color: var(--accent); font-size: 3.6rem; font-weight: 700; line-height: 1; text-align: right; }
.hidden { opacity: 0; }
</style>
