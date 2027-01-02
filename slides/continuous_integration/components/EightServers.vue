<!--
  Knight Capital's eight order routers. `old` lists the servers (0-based) that run the old code.
-->
<script setup lang="ts">
defineProps<{ old: number[]; names?: [string, string] }>()
</script>

<template>
  <svg class="servers" viewBox="0 0 877 150" role="img" :aria-label="`Eight servers. ${old.length} of them run the old code.`">
    <g v-for="i in 8" :key="i" :class="{ old: old.includes(i - 1) }" :transform="`translate(${(i - 1) * 111} 0)`">
      <rect class="box" x="2" y="2" width="96" height="108" rx="7" />
      <path class="slot" d="M16,24 H64 M16,48 H64 M16,72 H64" />
      <circle class="led" cx="82" cy="24" r="6" /><circle class="led" cx="82" cy="48" r="6" /><circle class="led" cx="82" cy="72" r="6" />
      <text class="tag" x="50" y="95">{{ old.includes(i - 1) ? '2003' : '2012' }}</text>
      <text class="name" x="50" y="134">{{ old.includes(i - 1) ? 'old code' : 'new code' }}</text>
    </g>
  </svg>
</template>

<style scoped>
.servers {
  display: block;
  width: 100%;
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.slot {
  stroke: var(--outline);
  stroke-width: 6px;
  stroke-linecap: round;
}
.led {
  fill: var(--outline);
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 19px;
  text-anchor: middle;
  dominant-baseline: central;
}
.tag {
  font-family: var(--font-mono);
  font-size: 17px;
  font-weight: 700;
}
.old .box {
  fill: var(--accent);
  stroke: var(--accent);
}
.old .slot {
  stroke: var(--on-accent);
}
.old .led,
.old .tag {
  fill: var(--on-accent);
}
.old .name {
  fill: var(--accent);
  font-weight: 700;
}
</style>
