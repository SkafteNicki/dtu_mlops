<!-- The same training image twice; the right one is brighter by 0.01 on a scale from 0 to 1 (3 of 255 levels). -->
<script setup lang="ts">
import a from '../images/spot-a.png'
import b from '../images/spot-b.png'
</script>

<template>
  <div class="spot">
    <img :src="a" alt="A computer-made fist on a white background" />
    <img :src="b" alt="The same fist, one percent brighter, which nobody can see" />
  </div>
</template>

<style scoped>
.spot {
  display: flex;
  gap: 16px;
}
img {
  width: calc(50% - 8px);
  border-radius: 6px;
}
</style>
