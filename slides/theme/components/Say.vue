<!--
  A speech bubble, for comic strips and jokes.

    <Say>Works on my machine.</Say>              tail at the bottom left
    <Say tail="right" shout>IT IS A ROCK</Say>   tail: left | right (bottom), or none; shout makes it bold and red
-->
<script setup lang="ts">
withDefaults(defineProps<{ tail?: string; shout?: boolean }>(), { tail: 'left', shout: false })
</script>

<template>
  <div class="say" :class="[tail, { shout }]"><slot /></div>
</template>

<style scoped>
.say {
  position: relative;
  display: inline-block;
  align-self: center;
  max-width: 100%;
  margin-bottom: 0.9rem;
  padding: 0.55rem 0.95rem;
  border: 2px solid var(--ink);
  border-radius: 16px;
  background: var(--paper);
  font-size: 1.15rem;
  font-weight: 500;
  line-height: 1.3;
}
.say :deep(p) {
  margin: 0;
}
.shout {
  border-color: var(--accent);
  color: var(--accent);
  font-weight: 700;
}
.left::after,
.right::after {
  position: absolute;
  bottom: -11px;
  width: 18px;
  height: 18px;
  border: solid;
  border-width: 0 2px 2px 0;
  border-color: inherit;
  background: var(--paper);
  content: '';
}
.left::after {
  left: 28px;
  transform: skewX(20deg) rotate(45deg);
}
.right::after {
  right: 28px;
  transform: skewX(-20deg) rotate(45deg);
}
</style>
