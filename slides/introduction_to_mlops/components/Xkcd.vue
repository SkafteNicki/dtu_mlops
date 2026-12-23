<script setup lang="ts">
import comic from '../images/xkcd-1838.png'
</script>

<template>
  <img
    :src="comic"
    alt="xkcd: This is your machine learning system? Yup, you pour the data into this big pile of linear algebra, then collect the answers on the other side. What if the answers are wrong? Just stir the pile until they start looking right."
    class="fig"
  />
</template>
