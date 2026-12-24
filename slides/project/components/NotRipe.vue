<!-- Data drift as a strip. Photo: Wikimedia Commons, CC BY 4.0. A Fuerte is green when it is ripe, so the model never says yes. -->
<script setup lang="ts">
import shop from '../images/fuerte.jpg'
</script>

<template>
  <div class="strip">
    <div class="panel photo">
      <div class="cap">Monday. The shop has a new supplier</div>
      <img :src="shop" alt="A basket of bright green Fuerte avocados in a shop, with a price sign" />
      <div class="cap under"><b>Fuerte:</b> stays green when it is ripe</div>
    </div>
    <div class="panel">
      <div class="cap">Thursday. It is soft</div>
      <Say tail="right">Not ripe.</Say>
      <svg viewBox="0 0 230 250"><g transform="translate(0 122) scale(0.72)"><Avocado /></g><g transform="translate(74 18) scale(0.88)"><Robot bare flip mood="happy" arms="point" /></g></svg>
    </div>
    <div class="panel">
      <div class="cap">Next week. It is fluffy</div>
      <Say tail="right">Still not ripe.</Say>
      <svg viewBox="0 0 230 250"><g transform="translate(0 122) scale(0.72)"><Avocado kind="rotten" /></g><g transform="translate(74 18) scale(0.88)"><Robot bare flip mood="smug" arms="point" /></g></svg>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: 1.55fr 1fr 1fr;
  gap: 0.8rem;
}
.panel {
  display: flex;
  flex-direction: column;
  align-items: center;
  height: 19.6rem;
  border: 2.5px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
  overflow: hidden;
}
.cap {
  align-self: stretch;
  padding: 0.45rem 0.8rem;
  font-size: 1.15rem;
  line-height: 1.3;
}
.photo img {
  width: 100%;
  min-height: 0;
  flex: 1;
  object-fit: cover;
}
.panel :deep(.say) {
  margin-top: 0.2rem;
  font-size: 1.35rem;
}
svg {
  flex: 1;
  width: 92%;
  min-height: 0;
}
</style>
