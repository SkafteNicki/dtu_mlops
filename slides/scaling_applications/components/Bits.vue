<!-- One hand with fewer and fewer grey levels, and below it the accuracy of our model with its weights cut to the same number of bits. -->
<script setup lang="ts">
import b8 from '../images/bits8.webp'
import b5 from '../images/bits5.webp'
import b4 from '../images/bits4.webp'
import b3 from '../images/bits3.webp'
import b2 from '../images/bits2.webp'

defineProps<{ shown: boolean }>()
// src: lab/bits.py, seed 1, one scale per layer: accuracy on the 372 test images
const B = [
  { bits: 8, levels: 256, img: b8, acc: 89 },
  { bits: 5, levels: 32, img: b5, acc: 91 },
  { bits: 4, levels: 16, img: b4, acc: 90 },
  { bits: 3, levels: 8, img: b3, acc: 33 },
  { bits: 2, levels: 4, img: b2, acc: 33 },
]
</script>

<template>
  <div class="bits">
    <div v-for="(b, i) in B" :key="b.bits">
      <div class="n">{{ b.bits }} bits</div>
      <img :src="b.img" :alt="`A hand showing scissors, drawn with ${b.levels} shades of grey`" />
      <div class="s">{{ b.levels }} shades</div>
      <div class="acc" :class="{ hid: !shown, bad: i > 2 }"><b>{{ b.acc }}%</b><span v-if="!i"> our model</span><i :style="{ width: `${b.acc}%` }" /></div>
    </div>
  </div>
</template>

<style scoped>
.bits {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 1rem;
}
img {
  display: block;
  width: 100%;
  border-radius: 5px;
}
.n {
  margin-bottom: 0.15rem;
  font-size: 1.5rem;
  font-weight: 700;
}
.s {
  color: var(--muted);
  font-size: 1.05rem;
}
.acc span {
  font-size: 1.05rem;
}
.acc b {
  font-size: 1.9rem;
  line-height: 1.25;
}
.acc i {
  display: block;
  height: 0.7rem;
  background: var(--outline);
}
.bad b {
  color: var(--accent);
}
.bad i {
  background: var(--accent);
}
.hid {
  visibility: hidden;
}
</style>
