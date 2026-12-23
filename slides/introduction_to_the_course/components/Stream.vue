<!-- Where the lectures are streamed, from ../logistics.ts. Empty: Slack. -->
<script setup lang="ts">
import { logistics } from '../logistics'
</script>

<template>
  <span>{{ logistics.stream || 'The links come on Slack.' }}</span>
</template>
