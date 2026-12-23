<!-- The model that never saw row 1,501 and up meets scissors. -->
<script setup lang="ts">
import scissors from '../images/hand-scissors.jpg'
</script>

<template>
  <div class="scene">
    <img :src="scissors" alt="Computer-generated hand showing scissors" />
    <div class="talk">
      <Say>That is a rock.</Say>
      <Robot mood="smug" arms="point" flip :size="210" />
    </div>
    <div class="talk">
      <Say tail="right">With two twigs on it.</Say>
      <Robot mood="happy" arms="shrug" :size="210" />
    </div>
    <div class="count">
      <div><b>0</b> of 124</div>
      <span>scissors found in the test set</span>
      <div class="row"><i :style="{ width: '67.7%' }">84 “rock”</i><i class="p" :style="{ width: '32.3%' }">40 “paper”</i></div>
    </div>
  </div>
</template>

<style scoped>
.scene {
  display: grid;
  grid-template-columns: 13.5rem 1fr 1fr 16.5rem;
  gap: 0.8rem;
  align-items: end;
  height: 18.6rem;
}
img {
  width: 100%;
  border-radius: 6px;
}
.talk {
  display: flex;
  flex-direction: column;
  align-items: center;
}
.talk :deep(.say) {
  white-space: nowrap;
}
.count {
  align-self: center;
  font-size: 1.25rem;
  line-height: 1.35;
}
.count div:first-child {
  font-size: 2rem;
  font-weight: 600;
}
.count b {
  color: var(--accent);
  font-size: 5rem;
  line-height: 1;
}
.row {
  display: flex;
  margin-top: 0.9rem;
}
.row i {
  padding: 0.4rem 0 0.4rem 0.45rem;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 1rem;
  font-style: normal;
  font-weight: 600;
  white-space: nowrap;
}
.row .p {
  background: var(--ink);
  color: var(--paper);
}
</style>
