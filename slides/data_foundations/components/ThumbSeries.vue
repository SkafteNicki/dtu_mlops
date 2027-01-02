<!-- Five frames of one computer-generated hand, all labelled rock in the dataset. -->
<script setup lang="ts">
import a from '../images/thumb-1.jpg'
import b from '../images/thumb-2.jpg'
import c from '../images/thumb-3.jpg'
import d from '../images/thumb-4.jpg'
import e from '../images/thumb-5.jpg'

defineProps<{ shown: boolean }>()
const FRAMES = [a, b, c, d, e]
</script>

<template>
  <div class="series">
    <div v-for="(f, i) in FRAMES" :key="i">
      <img :src="f" :alt="`Fist, thumb position ${i + 1} of 5`" />
      <b :class="{ shown }">{{ shown ? 'rock' : i + 1 }}</b>
    </div>
  </div>
</template>

<style scoped>
.series {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 0.8rem;
}
.series div {
  text-align: center;
}
img {
  width: 100%;
  border-radius: 6px;
}
b {
  display: block;
  margin-top: 0.2rem;
  color: var(--muted);
  font-size: 1.5rem;
}
.shown {
  color: var(--accent);
}
</style>
