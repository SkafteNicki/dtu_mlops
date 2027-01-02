<!-- The room votes with rock, paper, scissors. -->
<script setup lang="ts">
import { computed } from 'vue'
import rock from '../images/rock.jpg'
import paper from '../images/paper.jpg'
import scissors from '../images/scissors.jpg'
const props = defineProps<{ step: number }>()
const HANDS = [
  { img: rock, name: 'Batch', alt: 'A rock' },
  { img: paper, name: 'Online', alt: 'Paper' },
  { img: scissors, name: 'Edge', alt: 'Scissors' },
]
const CASES = [
  { q: 'New songs for you, every Monday', a: 0, why: 'You can’t hear them before Monday anyway' },
  { q: 'Is this card payment fraud?', a: 1, why: 'The shop waits, and the payment is new' },
  { q: 'Is this face the owner of the phone?', a: 2, why: 'Your face stays on the phone, also in a tunnel' },
  { q: 'Rock-paper-scissors referee at a festival', a: -1, why: 'It depends. How good is the network after 22:00?' },
]
const open = computed(() => props.step)
</script>

<template>
  <div>
    <div class="legend">
      <div v-for="h in HANDS" :key="h.name"><img :src="h.img" :alt="h.alt" /><b>{{ h.name }}</b></div>
    </div>
    <div v-for="(c, i) in CASES" :key="c.q" class="case">
      <span class="q">{{ c.q }}</span>
      <span class="a" :class="{ off: open <= i }">
        <img v-if="c.a >= 0" :src="HANDS[c.a].img" :alt="HANDS[c.a].name" /><b v-else class="mark">?</b>
        <span>{{ c.why }}</span>
      </span>
    </div>
  </div>
</template>

<style scoped>
.legend {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1.2rem;
  margin-bottom: 1rem;
}
.legend > div {
  display: flex;
  gap: 1.1rem;
  align-items: center;
  overflow: hidden;
  border: 2px solid var(--accent);
  border-radius: 8px;
  font-size: 1.8rem;
}
.legend img {
  width: 6.4rem;
  height: 6.4rem;
}
.case {
  display: grid;
  grid-template-columns: 1.08fr 1fr;
  gap: 1rem;
  align-items: center;
  height: 3.75rem;
  border-top: 1px solid var(--outline);
}
.q {
  font-size: 1.35rem;
  font-weight: 600;
}
.a {
  display: flex;
  gap: 0.8rem;
  align-items: center;
  font-size: 1.15rem;
  line-height: 1.25;
}
.a img,
.mark {
  flex: none;
  width: 3.1rem;
  height: 3.1rem;
  border-radius: 4px;
}
.mark {
  display: grid;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 2rem;
  place-items: center;
}
.off {
  visibility: hidden;
}
</style>
