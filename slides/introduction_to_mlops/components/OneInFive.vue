<!-- 21% of the photos are rejected: about one in five. -->
<template>
  <svg class="five" viewBox="0 0 875 172" role="img" aria-label="Five photos of eyes, one of them stamped unreadable">
    <g v-for="i in 5" :key="i" :transform="`translate(${84 + (i - 1) * 177} 86)`"><Fundus :bad="i === 4" /></g>
  </svg>
</template>

<style scoped>
.five {
  display: block;
  width: 100%;
}
</style>
