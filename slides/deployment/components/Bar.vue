<!-- "A QA engineer walks into a bar", next to the same orders sent to our API. Real answers from the nine-line app. -->
<script setup lang="ts">
import lizard from '../images/lizard.jpg'
defineProps<{ shown: boolean }>()
const ROWS = [
  { order: 'Orders a beer.', sent: 'a photo of a hand', code: '200', got: 'rock' },
  { order: 'Orders 0 beers.', sent: 'an empty file', code: '500', got: 'the app crashed', bad: true },
  { order: 'Orders 99999999999 beers.', sent: '12,000 × 12,000 pixels, 450 kB', code: '200', got: 'and 1 GB of memory', bad: true },
  { order: 'Orders a lizard.', sent: '', img: lizard, code: '200', got: '“rock”, 99% sure', bad: true },
]
</script>

<template>
  <div class="bar">
    <div class="head"><span>At the bar</span><span>At <code>/predict</code></span><span>What comes back</span></div>
    <div v-for="r in ROWS" :key="r.order" class="row">
      <span class="order">{{ r.order }}</span>
      <span class="sent"><img v-if="r.img" :src="r.img" alt="A green and brown lizard" /><template v-else>{{ r.sent }}</template></span>
      <span class="got" :class="{ bad: r.bad, off: !shown }"><b>{{ r.code }}</b> {{ r.got }}</span>
    </div>
  </div>
</template>

<style scoped>
.head,
.row {
  display: grid;
  grid-template-columns: 1.1fr 1.12fr 1fr;
  gap: 1rem;
  align-items: center;
}
.head {
  padding-bottom: 0.4rem;
  color: var(--muted);
  font-size: 1.1rem;
  font-weight: 600;
}
.row {
  height: 4.45rem;
  border-top: 1px solid var(--outline);
  font-size: 1.3rem;
}
.order {
  font-weight: 600;
}
img {
  width: 7.2rem;
  height: 3.8rem;
  border-radius: 4px;
  object-fit: cover;
  object-position: 80% 60%;
}
.got b {
  margin-right: 0.3rem;
  font-family: var(--font-mono);
}
.bad {
  color: var(--accent);
  font-weight: 600;
}
.off {
  visibility: hidden;
}
</style>
