<!-- Two failures. For which one does "try again" help? -->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
</script>

<template>
  <div class="strip">
    <div class="panel">
      <code>download: connection timed out</code>
      <div class="scene">
        <Robot :mood="shown ? 'happy' : 'worried'" :arms="shown ? 'up' : 'shrug'" :size="190" />
        <Say v-if="shown">Third time lucky!</Say>
      </div>
      <div class="verdict" :class="{ shown }">Yes. The network has moods.</div>
    </div>
    <div class="panel hl">
      <code>check: “lizard” is not a label</code>
      <div class="scene">
        <Robot :mood="shown ? 'dead' : 'worried'" :arms="shown ? 'down' : 'shrug'" :size="190" />
        <div v-if="shown" class="says">
          <span>try 1: lizard</span><span>try 2: lizard</span><span>try 3: <b>still a lizard</b></span>
        </div>
      </div>
      <div class="verdict" :class="{ shown }">No. Same file, same answer.</div>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1rem;
}
.panel {
  padding: 0.8rem 1rem 0.7rem;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
code {
  padding: 0 !important;
  font-size: 1.08rem !important;
  font-weight: 700;
}
.scene {
  display: flex;
  gap: 1rem;
  align-items: center;
  height: 13.2rem;
  padding-left: 0.6rem;
}
.says {
  display: grid;
  gap: 0.5rem;
  font-family: var(--font-mono);
  font-size: 1.05rem;
}
.says b {
  color: var(--accent);
}
.verdict {
  font-size: 1.35rem;
  font-weight: 700;
  visibility: hidden;
}
.verdict.shown {
  visibility: visible;
}
.hl .verdict {
  color: var(--accent);
}
</style>
