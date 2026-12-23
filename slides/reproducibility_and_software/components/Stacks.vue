<!-- Virtual machines next to containers. VMs first, containers on click 1. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const col = (i: number) => i * 138
</script>

<template>
  <svg class="stacks" viewBox="0 0 877 356" role="img" aria-label="Left: three virtual machines, each with its own app, libraries and guest operating system, on a hypervisor. Right: three containers with only app and libraries that share one host operating system.">
    <g :class="{ hidden: step < 0 }">
      <text class="head" x="205" y="16">Virtual machines</text>
      <g v-for="i in [0, 1, 2]" :key="i">
        <rect class="app" :x="col(i)" y="42" width="130" height="46" rx="4" /><text class="inv" :x="col(i) + 65" y="65">app</text>
        <rect :x="col(i)" y="94" width="130" height="46" rx="4" /><text :x="col(i) + 65" y="117">libraries</text>
        <rect class="os" :x="col(i)" y="146" width="130" height="84" rx="4" /><text class="b" :x="col(i) + 65" y="176">guest OS</text><text class="s" :x="col(i) + 65" y="203">+ kernel</text>
      </g>
      <rect y="236" width="406" height="42" rx="4" /><text x="203" y="257">hypervisor</text>
      <rect y="284" width="406" height="42" rx="4" /><text x="203" y="305">hardware</text>
    </g>
    <g transform="translate(471 0)" class="fade" :class="{ hidden: step < 1 }">
      <text class="head" x="205" y="16">Containers</text>
      <g v-for="i in [0, 1, 2]" :key="i">
        <rect class="app" :x="col(i)" y="94" width="130" height="46" rx="4" /><text class="inv" :x="col(i) + 65" y="117">app</text>
        <rect :x="col(i)" y="146" width="130" height="46" rx="4" /><text :x="col(i) + 65" y="169">libraries</text>
      </g>
      <text class="s" x="203" y="58">nothing to boot: starts in about a second</text>
      <rect class="hotline" y="198" width="406" height="80" rx="4" /><text class="b" x="203" y="226">one operating system, one kernel</text><text class="s" x="203" y="254">shared by all containers, through Docker</text>
      <rect y="284" width="406" height="42" rx="4" /><text x="203" y="305">hardware</text>
    </g>
  </svg>
</template>

<style scoped>
.stacks { display: block; width: 100%; }
.fade { transition: opacity 0.4s; }
.hidden { opacity: 0; }
rect { fill: var(--surface); stroke: var(--outline); stroke-width: 2px; }
.app { fill: var(--accent); stroke: var(--accent); }
.os { fill: var(--line); }
.hotline { stroke: var(--accent); stroke-width: 3px; }
text { fill: var(--ink); font-family: var(--font-sans); font-size: 20px; text-anchor: middle; dominant-baseline: central; }
.head { font-size: 25px; font-weight: 700; }
.b { font-weight: 700; }
.s { fill: var(--muted); font-size: 19px; }
.inv { fill: var(--on-accent); font-weight: 600; }
</style>
