<!-- Same model, same scan, two hospitals. -->
<script setup lang="ts">
defineProps<{ lines: string[] }>()
</script>

<template>
  <div class="strip">
    <div v-for="(p, i) in [{ where: 'Hospital A', mood: 'happy', arms: 'shrug' }, { where: 'Hospital B', mood: 'surprised', arms: 'up', shout: true }]" :key="p.where" class="panel">
      <div class="cap">{{ p.where }}</div>
      <div class="bubble"><Say :shout="p.shout"><span :data-visual-prop="`lines.${i}`">{{ lines[i] }}</span></Say></div>
      <svg viewBox="0 0 400 214" role="img" :aria-label="`${p.where}: the robot doctor says: ${lines[i]}`">
        <g transform="translate(6 4) scale(0.83)">
          <Robot bare :mood="p.mood" :arms="p.arms" />
          <path class="scope" d="M76,136 Q78,172 100,174 Q122,172 124,136" />
          <circle class="bell" cx="100" cy="178" r="9" />
          <circle class="mirror" cx="100" cy="42" r="13" />
          <circle class="hole" cx="100" cy="42" r="4.5" />
        </g>
        <!-- the scan: identical in both panels -->
        <g transform="translate(214 14)">
          <rect class="film" width="166" height="152" rx="6" />
          <path class="bone" d="M83,16 V136 M83,36 Q46,28 36,58 M83,36 Q120,28 130,58 M83,58 Q42,50 32,84 M83,58 Q124,50 134,84 M83,80 Q44,74 34,108 M83,80 Q122,74 132,108 M83,102 Q50,98 44,126 M83,102 Q116,98 122,126" />
          <circle class="spot" cx="111" cy="70" r="8" />
          <text x="83" y="178">same patient, same scan</text>
        </g>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.strip { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.panel { display: flex; flex-direction: column; padding: 0.6rem 1rem 0; border: 3px solid var(--ink); border-radius: 6px; background: var(--surface); }
.cap { color: var(--muted); font-size: 1.15rem; font-weight: 600; }
.bubble { display: flex; margin-top: 0.3rem; }
.bubble :deep(.say) { font-size: 1.4rem; }
svg { display: block; width: 100%; }
.scope { fill: none; stroke: var(--robot-edge); stroke-width: 6px; }
.bell, .mirror { fill: #e8e6e4; stroke: var(--robot-edge); stroke-width: 3px; } /* encoding: steel */
.hole { fill: #1d1a1b; } /* encoding: steel */
.film { fill: #10202c; stroke: var(--outline); stroke-width: 2px; } /* encoding: x-ray film */
.bone { fill: none; stroke: #c9dce8; stroke-width: 6px; stroke-linecap: round; opacity: 0.85; } /* encoding: x-ray */
.spot { fill: #ffffff; } /* encoding: x-ray */
text { fill: var(--ink); font-family: var(--font-sans); font-size: 18px; text-anchor: middle; }
</style>
