<!-- The cover scene again, with a rocket on the car: the GPU gets infinitely fast, the tractor does not care. -->
<template>
  <svg class="road-scene" viewBox="0 0 877 246" role="img" aria-label="The race car now has a rocket engine and is still stuck behind the tractor">
    <path class="road" d="M0,176 H877 V244 H0 Z" />
    <path class="stripe" d="M0,232 H877" />
    <g transform="translate(130 214)"><Car rocket mood="dead" arms="shrug" /></g>
    <g transform="translate(500 210)"><Tractor /></g>
  </svg>
</template>

<style scoped>
.road-scene {
  display: block;
  width: 100%;
  overflow: visible;
}
.road {
  fill: #4a4546; /* encoding: asphalt */
}
.stripe {
  stroke: #ffffff; /* encoding: road paint */
  stroke-width: 5px;
  stroke-dasharray: 46 30;
}
</style>
