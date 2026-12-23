<!-- A "model" that only remembers its training images: perfect on its own test split, lost on new hands. Then why. -->
<script setup lang="ts">
import a1 from '../images/twin-1a.jpg'
import b1 from '../images/twin-1b.jpg'
import a2 from '../images/twin-2a.jpg'
import b2 from '../images/twin-2b.jpg'
import a3 from '../images/twin-3a.jpg'
import b3 from '../images/twin-3b.jpg'

defineProps<{ shown: boolean }>()
const PAIRS = [[a1, b1], [a2, b2], [a3, b3]]
</script>

<template>
  <div class="wrap">
    <div class="bars">
      <div class="bar"><span>Our test split, 231 images</span><i style="width: 100%">100%</i></div>
      <div class="bar new"><span>372 images of hands it has never seen</span><i style="width: 40%">40%</i></div>
    </div>
    <slot v-if="!shown" />
    <div v-else class="pairs">
      <div class="side"><b>train</b><b class="t">test</b></div>
      <div v-for="(p, i) in PAIRS" :key="i" class="pair">
        <img :src="p[0]" alt="A training image" />
        <img class="t" :src="p[1]" alt="The next frame of the same hand, in the test split" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.wrap {
  display: grid;
  grid-template-columns: 1fr 1.12fr;
  gap: 2rem;
  align-items: center;
}
.bar {
  margin-bottom: 1.3rem;
  font-size: 1.2rem;
}
.bar i {
  display: block;
  margin-top: 0.3rem;
  padding: 0.75rem 1rem;
  background: var(--ink);
  color: var(--paper);
  font-size: 2.1rem;
  font-style: normal;
  font-weight: 700;
  line-height: 1;
}
.new i {
  background: var(--accent);
  color: var(--on-accent);
}
.pairs {
  display: grid;
  grid-template-columns: auto repeat(3, 1fr);
  gap: 0.6rem;
}
.side {
  display: grid;
  grid-template-rows: 1fr 1fr;
  align-items: center;
  font-size: 1.2rem;
}
.side .t {
  color: var(--accent);
}
.pair {
  display: grid;
  gap: 0.6rem;
}
img {
  display: block;
  width: 100%;
  border-radius: 5px;
}
img.t {
  outline: 3px solid var(--accent);
}
</style>
