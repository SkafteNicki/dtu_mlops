<!-- src: slides/day5_project.pdf p. 18 (four criteria), plus monitoring, which report question 26 asks about. -->
<script setup lang="ts">
const YES = [
  ['Could we run it again?', 'code, data and experiments are versioned'],
  ['Does it run without you?', 'tests and builds start by themselves'],
  ['Can a stranger use it?', 'the model is deployed and answers'],
  ['Would you notice if it broke?', 'monitoring, and a way back to new data'],
  ['Did you do it together?', 'everybody shows up in the git history'],
]
</script>

<template>
  <div class="look">
    <div>
      <div v-for="([q, a], i) in YES" :key="q" class="row">
        <b class="nr">{{ i + 1 }}</b>
        <div><h3>{{ q }}</h3>{{ a }}</div>
      </div>
    </div>
    <div class="not">
      <h4>We do not look at</h4>
      <div class="x">how well the model performs</div>
      <div class="x">how complex the model and the data are</div>
      <Robot mood="sad" arms="down" badge="69%" :size="205" />
    </div>
  </div>
</template>

<style scoped>
.look {
  display: grid;
  grid-template-columns: 1.55fr 1fr;
  gap: 2.2rem;
}
.row {
  display: flex;
  gap: 1.1rem;
  align-items: center;
  height: 4.75rem;
  border-top: 1.5px solid var(--outline);
  font-size: 1.2rem;
  line-height: 1.3;
}
.row h3 {
  margin: 0;
  font-size: 1.5rem;
}
.nr {
  width: 2rem;
  color: var(--accent);
  font-size: 2.4rem;
}
.not {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 1rem 1.2rem 0.6rem;
  border-radius: 6px;
  background: var(--surface);
  text-align: center;
}
.x {
  margin: 0.4rem 0;
  font-size: 1.4rem;
  font-weight: 600;
  line-height: 1.25;
}
.not :deep(.robot) {
  margin-top: auto;
}
</style>
