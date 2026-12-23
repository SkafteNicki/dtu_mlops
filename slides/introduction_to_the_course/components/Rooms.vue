<!-- Where we are, from ../logistics.ts. Empty: a pointer that is always true. -->
<script setup lang="ts">
import { logistics } from '../logistics'
</script>

<template>
  <span>{{ logistics.rooms ? `Where we are: ${logistics.rooms}.` : 'Rooms and hours: see #general on Slack.' }}</span>
</template>
