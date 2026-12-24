<!-- One molecule, one script, four operating systems. Carbon 2 of compound 1b in Neupane et al. 2019, Table 2. -->
<script setup lang="ts">
defineProps<{ reveal: boolean }>()
const PC = [
  { os: 'Ubuntu 16', v: '36.0' },
  { os: 'Windows 10', v: '37.7' },
  { os: 'macOS Mavericks', v: '37.7' },
  { os: 'macOS Mojave', v: '39.3' },
]
</script>

<template>
  <svg class="pcs" viewBox="0 0 877 218" role="img" aria-label="The same script gives 36.0 on Ubuntu 16, 37.7 on Windows 10 and macOS Mavericks, and 39.3 on macOS Mojave">
    <g v-for="(p, i) in PC" :key="p.os" :transform="`translate(${i * 224} 0)`">
      <rect class="case" x="0" y="2" width="205" height="136" rx="8" />
      <rect class="screen" x="10" y="12" width="185" height="116" rx="3" />
      <text class="v" :class="{ hot: reveal && p.v !== '37.7' }" x="102" y="70">{{ p.v }}</text>
      <path class="foot" d="M82,138 H122 L130,160 H74 Z" />
      <text class="os" x="102" y="190">{{ p.os }}</text>
    </g>
  </svg>
</template>

<style scoped>
.pcs { display: block; width: 100%; }
.case { fill: var(--robot-metal); }
.screen { fill: #1d1a1b; } /* encoding: monitor */
.foot { fill: var(--robot-metal); }
text { font-family: var(--font-sans); text-anchor: middle; dominant-baseline: central; }
.v { fill: #ffffff; font-size: 50px; font-weight: 700; transition: fill 0.3s; } /* encoding: monitor */
.hot { fill: #ff6b74; } /* encoding: monitor */
.os { fill: var(--ink); font-size: 23px; font-weight: 600; }
</style>
