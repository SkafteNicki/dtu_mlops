<!-- The 24 photos of the new batch: eight times paper, rock and scissors. -->
<script setup lang="ts">
import batch from '../images/batch-002.jpg'
</script>

<template>
  <img class="batch" :src="batch" alt="24 photos of real hands on a green table: eight times paper, eight times rock, eight times scissors" />
</template>

<style scoped>
.batch {
  width: 100%;
  border-radius: 6px;
}
</style>
