<!--
  A task for the room.

    <Discuss :min="2">What would you monitor first?</Discuss>       "Turn to your neighbour · 2 min"
    <Discuss label="Hands up">Who has lost a model file?</Discuss>
-->
<script setup lang="ts">
withDefaults(defineProps<{ label?: string; min?: number }>(), { label: 'Turn to your neighbour' })
</script>

<template>
  <div class="discuss">
    <div class="mark" aria-hidden="true">?</div>
    <div>
      <div class="label">{{ label }}<template v-if="min"> · {{ min }} min</template></div>
      <slot />
    </div>
  </div>
</template>

<style scoped>
.discuss {
  display: flex;
  gap: 1.1rem;
  align-items: center;
  padding: 0.9rem 1.2rem;
  border: 2px solid var(--accent);
  border-radius: 8px;
  font-size: 1.25rem;
  line-height: 1.35;
}
.mark {
  display: grid;
  flex: none;
  width: 3.2rem;
  height: 3.2rem;
  border-radius: 50%;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 2.2rem;
  font-weight: 700;
  place-items: center;
}
.label {
  color: var(--accent);
  font-size: 0.85rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.discuss :deep(p) {
  margin: 0;
}
</style>
