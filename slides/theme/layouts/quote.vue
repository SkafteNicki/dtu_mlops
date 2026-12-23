<!-- A quote that fills the slide. The slot holds a markdown blockquote; `author` in the frontmatter is the byline. -->
<script setup lang="ts">
defineProps<{ author?: string }>()
</script>

<template>
  <div class="slidev-layout quote">
    <slot />
    <div v-if="author" class="who">{{ author }}</div>
  </div>
</template>

<style scoped>
.quote {
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.quote :deep(blockquote) {
  max-width: 88%;
  padding-left: 1.8rem;
  border-left-width: 5px;
  font-size: 2.1rem;
}
.who {
  margin-top: 1rem;
  padding-left: 2.1rem;
  color: var(--muted);
}
</style>
