<!-- One big statement or figure, centred both ways. -->
<template>
  <div class="slidev-layout center"><slot /></div>
</template>

<style scoped>
.center {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
}
.center :deep(h1) {
  max-width: 85%;
  font-size: 3rem;
}
</style>
