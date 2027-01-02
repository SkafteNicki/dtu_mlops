<!-- Nine training and test images from the Rock-Paper-Scissors dataset. -->
<script setup lang="ts">
import hands from '../images/hands.jpg'
</script>

<template>
  <img class="hands" :src="hands" alt="Nine computer-generated hands showing rock, paper and scissors" />
</template>

<style scoped>
.hands {
  display: block;
  width: 19.5rem;
  margin: 0 auto;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
}
</style>
