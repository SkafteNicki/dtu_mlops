<!-- Shadow, canary, A/B: twenty users each. Red users see the answer of the new model. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const WAYS = [
  { name: 'Shadow', n: 0, sees: 'Nobody sees v2', q: 'Does it survive real photos?', how: 'It gets a copy of every photo. You compare the answers later.' },
  { name: 'Canary', n: 1, sees: '5% see v2', q: 'Does anything break?', how: 'Fine for an hour? Then 25%, 50%, 100%. Trouble? Back to 0.' },
  { name: 'A/B test', n: 10, sees: 'Half see v2', q: 'Is it better for people?', how: 'Decide what “better” means before you start, not after.' },
]
</script>

<template>
  <div v-if="step === 0" class="ask"><slot /></div>
  <div v-else class="cols">
    <div v-for="(w, k) in WAYS" :key="w.name" :class="{ off: step <= k }">
      <div class="name">{{ w.name }}</div>
      <div class="q">{{ w.q }}</div>
      <svg viewBox="0 0 270 116" role="img" :aria-label="w.sees">
        <g v-for="i in 20" :key="i" :transform="`translate(${((i - 1) % 10) * 27 + 13} ${i > 10 ? 78 : 18})`" :class="{ on: w.n === 10 ? i % 2 === 0 : i <= w.n }">
          <circle cy="-4" r="8.5" /><path d="M-11,28 V18 a11,11 0 0 1 22,0 V28 z" />
        </g>
      </svg>
      <div class="sees">{{ w.sees }}</div>
      <div class="how">{{ w.how }}</div>
    </div>
  </div>
</template>

<style scoped>
.ask {
  display: grid;
  height: 23rem;
  align-content: center;
}
.cols {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1.8rem;
}
.cols > div {
  padding-top: 0.5rem;
  border-top: 2px solid var(--ink);
}
.off {
  visibility: hidden;
}
.name {
  font-size: 1.9rem;
  font-weight: 700;
  line-height: 1.2;
}
.q {
  color: var(--muted);
  font-size: 1.3rem;
}
svg {
  display: block;
  width: 100%;
  margin: 0.8rem 0 0.4rem;
}
circle,
path {
  fill: var(--outline);
}
.on circle,
.on path {
  fill: var(--accent);
}
.sees {
  color: var(--accent);
  font-size: 1.5rem;
  font-weight: 700;
}
.how {
  margin-top: 0.2rem;
  font-size: 1.18rem;
  line-height: 1.35;
}
</style>
