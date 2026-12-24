<!-- Per-slide chrome: the DTU logo on every slide, the page number on all but cover and section slides. -->
<script setup lang="ts">
import { computed } from 'vue'
import { useSlideContext } from '@slidev/client'

const { $page, $frontmatter } = useSlideContext()
const bare = computed(() => ['cover', 'section'].includes($frontmatter.layout ?? '') || $page.value === 1)
</script>

<template>
  <div class="chrome">
    <DtuLogo />
    <span v-if="!bare" class="pageno">{{ $page }}</span>
  </div>
</template>
