<!-- xkcd 2054, imported here so that the image is found on every page. -->
<script setup lang="ts">
import comic from '../images/xkcd-2054.png'
</script>

<template>
  <img
    :src="comic"
    alt="xkcd comic. Check it out, I made a fully automated data pipeline that collects and processes all the information we need. Is it a giant house of cards built from random scripts that will all completely collapse the moment any input does anything weird? It might not be. I guess that's someth... Whoops, just collapsed. Hang on, I can patch it."
  />
</template>

<style scoped>
img {
  display: block;
  width: 100%;
  padding: 1rem;
  border-radius: 6px;
  background: #ffffff; /* encoding: the comic is black on white */
}
</style>
