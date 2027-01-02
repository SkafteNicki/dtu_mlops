<!-- Three real test photos with the answer of the model, once the class names are in the wrong order. -->
<script setup lang="ts">
import paper from '../images/paper.jpg'
import rock from '../images/rock.jpg'
import scissors from '../images/scissors.jpg'
const P = [[paper, 'paper', 'rock'], [rock, 'rock', 'paper'], [scissors, 'scissors', 'scissors']]
</script>

<template>
  <div class="three">
    <div v-for="p in P" :key="p[1]" :class="{ bad: p[1] !== p[2] }">
      <img :src="p[0]" :alt="`A hand showing ${p[1]}`" />
      <b>“{{ p[2] }}”</b>
    </div>
  </div>
</template>

<style scoped>
.three {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.8rem;
}
.three > div {
  text-align: center;
}
img {
  display: block;
  width: 100%;
  border: 3px solid var(--outline);
  border-radius: 6px;
}
b {
  display: block;
  margin-top: 0.4rem;
  font-size: 1.6rem;
}
.bad img {
  border-color: var(--accent);
}
.bad b {
  color: var(--accent);
}
</style>
