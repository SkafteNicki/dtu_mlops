<!-- Our own app's /docs page, imported here so that the image is found on every page. -->
<script setup lang="ts">
import shot from '../images/docs.webp'
</script>

<template>
  <img
    class="fig"
    :src="shot"
    alt="The FastAPI documentation page of our app: the endpoint POST /predict, a Try it out button and one required file"
  />
</template>
