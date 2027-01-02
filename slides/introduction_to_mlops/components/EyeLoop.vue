<!-- The clinic problem on its way around the lifecycle loop. One stage per click. -->
<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ step: number }>()
const LAP: [string, string][] = [
  ['Monitor', 'They read the logs: one photo in five gets no answer.'],
  ['Feedback', 'They ask the nurses, who can still read some of those photos.'],
  ['Data', 'Better photos: train the camera staff, try darker rooms.'],
  ['Evaluate', 'Meanwhile: a test on 7,651 real patients, not on an archive.'],
  ['Deploy', 'A specialist now reads the photos that the model rejects.'],
]
const lit = computed(() => LAP.slice(0, props.step).map(([s]) => s))
</script>

<template>
  <div class="lap">
    <LifecycleLoop :highlight="lit" center="second lap" :size="396" />
    <div>
      <div v-for="([s, t], i) in LAP" :key="s" class="row" :class="{ off: i >= step, now: i === step - 1 }"><b>{{ s }}</b><span>{{ t }}</span></div>
    </div>
  </div>
</template>

<style scoped>
.lap {
  display: grid;
  grid-template-columns: 396px 1fr;
  gap: 2.2rem;
  align-items: center;
}
.row {
  display: grid;
  grid-template-columns: 7rem 1fr;
  align-items: center;
  min-height: 4.7rem;
  border-top: 1px solid var(--line);
  font-size: 1.28rem;
  line-height: 1.3;
  transition: opacity 0.25s;
}
.row b {
  font-size: 1.4rem;
}
.now b {
  color: var(--accent);
}
.off {
  opacity: 0;
}
</style>
