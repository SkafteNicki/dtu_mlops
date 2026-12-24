<!-- One avocado on five days, shuffled. `shown` reveals the day and the stage. src: Xavier et al. 2024, sample T10-035. -->
<script setup lang="ts">
import s1 from '../images/stage-1.jpg'
import s2 from '../images/stage-2.jpg'
import s3 from '../images/stage-3.jpg'
import s4 from '../images/stage-4.jpg'
import s5 from '../images/stage-5.jpg'

defineProps<{ shown: boolean }>()
const PHOTOS = [
  { src: s5, day: 22, stage: 'Too late' },
  { src: s2, day: 8, stage: 'Almost' },
  { src: s4, day: 15, stage: 'Mash it', hit: true },
  { src: s1, day: 4, stage: 'Not ripe' },
  { src: s3, day: 11, stage: 'Slice it' },
]
</script>

<template>
  <div class="row">
    <figure v-for="(p, i) in PHOTOS" :key="i" :class="{ hit: shown && p.hit, dim: shown && !p.hit }">
      <div class="pic"><img :src="p.src" :alt="`Photo of an avocado, option ${'ABCDE'[i]}`" /><b>{{ 'ABCDE'[i] }}</b></div>
      <figcaption :class="{ hidden: !shown }"><b>{{ p.stage }}</b>day {{ p.day }}</figcaption>
    </figure>
  </div>
</template>

<style scoped>
.row {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 0.9rem;
}
figure {
  margin: 0;
  border: 3px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  overflow: hidden;
}
.pic {
  position: relative;
}
img {
  display: block;
  width: 100%;
  height: 14.6rem;
  object-fit: cover;
}
.pic b {
  position: absolute;
  top: 0.4rem;
  left: 0.4rem;
  display: grid;
  width: 2.4rem;
  height: 2.4rem;
  border-radius: 50%;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 1.5rem;
  place-items: center;
}
figcaption {
  padding: 0.35rem 0.3rem 0.45rem;
  font-size: 1.1rem;
  line-height: 1.25;
  text-align: center;
}
figcaption b {
  display: block;
  font-size: 1.35rem;
}
.hit {
  border-color: var(--accent);
}
.hit figcaption {
  background: var(--accent);
  color: var(--on-accent);
}
.hidden {
  visibility: hidden;
}
</style>
