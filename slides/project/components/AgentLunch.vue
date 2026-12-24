<!-- One tall panel: the coding agent and the student. -->
<template>
  <div class="panel">
    <Say tail="left">I refactored the project while you had lunch.</Say>
    <div class="you">Great! On which branch?</div>
    <Say tail="left" shout>main</Say>
    <Robot mood="smug" arms="hips" badge="+8,214" :size="190" />
  </div>
</template>

<style scoped>
.panel {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  height: 25.4rem;
  padding: 0.9rem 1rem 0;
  border: 2.5px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
.panel :deep(.say) {
  align-self: flex-start;
  font-size: 1.25rem;
}
.you {
  align-self: flex-end;
  margin-bottom: 0.7rem;
  padding: 0.5rem 0.95rem;
  border-radius: 16px;
  background: var(--ink);
  color: var(--paper);
  font-size: 1.25rem;
  font-weight: 500;
}
.panel :deep(.robot) {
  margin-top: auto;
}
</style>
