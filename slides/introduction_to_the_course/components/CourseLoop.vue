<!-- The lifecycle as the map of the three weeks. step 0-2 lights a week, step 3 lights the whole loop. -->
<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ step: number }>()
const WEEKS = [
  { stages: ['Data', 'Experiment', 'Train', 'Evaluate'], title: 'Others can rerun it', text: 'git, Docker, experiment logging, data pipelines' },
  { stages: ['Package', 'Deploy'], title: 'Others can use it', text: 'automatic tests, the cloud, an API' },
  { stages: ['Monitor', 'Feedback'], title: 'You notice when it breaks', text: 'and new photos go back into the data' },
]
const lit = computed(() => (props.step >= 3 ? WEEKS.flatMap((w) => w.stages) : WEEKS[props.step].stages))
const center = computed(() => (props.step >= 3 ? 'closed' : `week ${props.step + 1}`))
</script>

<template>
  <div class="map">
    <LifecycleLoop :highlight="lit" :center="center" :size="410" />
    <div>
      <div v-for="(w, i) in WEEKS" :key="i" class="week" :class="{ on: step === i || step >= 3 }">
        <b>{{ i + 1 }}</b>
        <div><h3>{{ w.title }}</h3>{{ w.text }}</div>
      </div>
      <div class="pay" :class="{ hidden: step < 3 }"><b>33% → 93%</b><span>on real hands, with 5 labelled photos per class&nbsp;[2]</span></div>
    </div>
  </div>
</template>

<style scoped>
.map {
  display: grid;
  grid-template-columns: 1fr 1.05fr;
  gap: 2rem;
  align-items: center;
}
.week {
  display: flex;
  gap: 1.1rem;
  align-items: center;
  padding: 0.75rem 0;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 1.15rem;
  opacity: 0.6;
  transition: opacity 0.25s;
}
.week > b {
  width: 2rem;
  font-size: 2.7rem;
  line-height: 1;
}
.week h3 {
  margin: 0;
  font-size: 1.5rem;
}
.week.on {
  color: var(--ink);
  opacity: 1;
}
.week.on > b {
  color: var(--accent);
}
.pay {
  display: flex;
  gap: 1rem;
  align-items: center;
  margin-top: 0.4rem;
  padding: 0.7rem 1rem;
  border-left: 4px solid var(--accent);
  background: var(--surface);
  line-height: 1.3;
}
.pay b {
  color: var(--accent);
  font-size: 1.8rem;
  white-space: nowrap;
}
.hidden {
  visibility: hidden;
}
</style>
