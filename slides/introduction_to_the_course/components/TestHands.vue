<!-- Three images from the computer-generated test set, one above each answer of the quiz. -->
<script setup lang="ts">
import paper from '../images/paper-2.jpg'
import rock from '../images/rock-1.jpg'
import scissors from '../images/scissors-2.jpg'

const HANDS = [
  { name: 'rock', src: rock },
  { name: 'paper', src: paper },
  { name: 'scissors', src: scissors },
]
</script>

<template>
  <div class="hands">
    <img v-for="h in HANDS" :key="h.name" :src="h.src" :alt="`Computer-generated hand showing ${h.name}`" />
  </div>
</template>

<style scoped>
.hands {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.8rem;
}
img {
  width: 100%;
  height: 11.4rem;
  border-radius: 6px;
  background: #fff; /* encoding: the images have a white background */
  object-fit: contain;
}
</style>
