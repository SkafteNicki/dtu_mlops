<!-- The five days in order, with the label and what our small model says. Held-out predictions, see research notes. -->
<script setup lang="ts">
import s1 from '../images/stage-1.jpg'
import s2 from '../images/stage-2.jpg'
import s3 from '../images/stage-3.jpg'
import s4 from '../images/stage-4.jpg'
import s5 from '../images/stage-5.jpg'

const DAYS = [
  { src: s1, day: 4, says: 'Not ripe' },
  { src: s2, day: 8, says: 'Almost' },
  { src: s3, day: 11, says: 'Slice it' },
  { src: s4, day: 15, says: 'Mash it' },
  { src: s5, day: 22, says: 'Mash it', wrong: true },
]
</script>

<template>
  <div class="row">
    <div class="side"><span>Day</span><span>The model says</span></div>
    <figure v-for="d in DAYS" :key="d.day" :class="{ wrong: d.wrong }">
      <div class="day">{{ d.day }}</div>
      <img :src="d.src" :alt="`The avocado on day ${d.day}`" />
      <figcaption>{{ d.says }}<mdi-close-thick v-if="d.wrong" /><mdi-check-bold v-else /></figcaption>
    </figure>
  </div>
</template>

<style scoped>
.row {
  display: grid;
  grid-template-columns: 5.6rem repeat(5, 1fr);
  gap: 0.6rem;
}
.side {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  color: var(--muted);
  font-size: 1.1rem;
  line-height: 1.2;
}
.side span:last-child {
  padding-bottom: 0.2rem;
}
figure {
  margin: 0;
  text-align: center;
}
.day {
  font-size: 1.1rem;
  font-weight: 600;
  line-height: 1.5;
}
img {
  display: block;
  width: 100%;
  height: 11rem;
  object-fit: cover;
  object-position: 50% 45%;
}
figcaption {
  display: flex;
  gap: 0.3rem;
  align-items: center;
  justify-content: center;
  height: 2.4rem;
  background: var(--surface);
  font-size: 1.2rem;
  font-weight: 600;
}
.wrong figcaption {
  background: var(--accent);
  color: var(--on-accent);
}
.wrong img {
  outline: 3px solid var(--accent);
  outline-offset: -3px;
}
</style>
