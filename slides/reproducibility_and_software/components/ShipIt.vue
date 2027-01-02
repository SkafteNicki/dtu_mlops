<!-- "Works on my machine", the origin story of containers as a robot strip. -->
<script setup lang="ts">
defineProps<{ lines: string[] }>()
</script>

<template>
  <div class="strip">
    <div class="panel">
      <div class="bubble"><Say><span data-visual-prop="lines.0">{{ lines[0] }}</span></Say></div>
      <svg viewBox="0 0 280 262" role="img" aria-label="A smug robot holds its laptop">
        <g transform="translate(34 6)">
          <Robot bare mood="smug" arms="hold">
            <template #hold>
              <rect class="screen" x="-40" y="-34" width="80" height="50" rx="4" />
              <text class="ok" x="0" y="-9">✓</text>
              <path class="base" d="M-48,16 H48 L42,26 H-42 Z" />
            </template>
          </Robot>
        </g>
      </svg>
    </div>
    <div class="panel">
      <div class="bubble"><Say tail="right"><span data-visual-prop="lines.1">{{ lines[1] }}</span></Say></div>
      <svg viewBox="0 0 280 262" role="img" aria-label="A grey robot in a tie answers, hands on its hips">
        <g transform="translate(42 6)" class="boss">
          <Robot bare mood="angry" arms="hips" />
          <path class="tie" d="M92,136 H108 L105,148 L112,184 L100,196 L88,184 L95,148 Z" />
        </g>
      </svg>
    </div>
    <div class="panel">
      <div class="bubble"><Say><span data-visual-prop="lines.2">{{ lines[2] }}</span></Say></div>
      <svg viewBox="0 0 280 262" role="img" aria-label="The robot sails away in a shipping container with its laptop">
        <g transform="translate(72 -2) scale(0.66)"><Robot bare mood="happy" arms="up" /></g>
        <path class="box" d="M52,106 H228 V190 H52 Z" />
        <path class="ribs" d="M74,114 V182 M96,114 V182 M184,114 V182 M206,114 V182" />
        <text class="label" x="140" y="149">MY PC</text>
        <path class="hull" d="M16,190 H264 L240,232 H42 Z" />
        <path class="sea" d="M0,236 q17,-14 35,0 t35,0 t35,0 t35,0 t35,0 t35,0 t35,0 t35,0 V262 H0 Z" />
      </svg>
    </div>
  </div>
</template>

<style scoped>
.strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; }
.panel { display: flex; flex-direction: column; justify-content: space-between; overflow: hidden; padding: 0.8rem 0 0; border: 3px solid var(--ink); border-radius: 6px; background: var(--surface); }
.bubble { display: flex; min-height: 5rem; align-items: flex-end; padding: 0 0.9rem; }
.panel:nth-child(2) .bubble { justify-content: flex-end; }
.bubble :deep(.say) { align-self: flex-end; font-size: 1.25rem; }
svg { display: block; width: 100%; }
.screen { fill: #1d1a1b; stroke: var(--robot-edge); stroke-width: 3px; } /* encoding: laptop */
.base { fill: #d8d4d1; stroke: var(--robot-edge); stroke-width: 3px; } /* encoding: laptop */
.ok { fill: #ffffff; font-size: 30px; font-weight: 700; text-anchor: middle; dominant-baseline: central; } /* encoding: laptop */
.boss { --robot: var(--robot-metal); }
.tie { fill: var(--accent); stroke: var(--robot-edge); stroke-width: 2.5px; }
.box { fill: var(--accent); stroke: var(--robot-edge); stroke-width: 4px; }
.ribs { stroke: var(--robot-edge); stroke-width: 3px; opacity: 0.45; }
.label { fill: var(--on-accent); font-family: var(--font-sans); font-size: 27px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }
.hull { fill: var(--robot-metal); stroke: var(--robot-edge); stroke-width: 4px; }
.sea { fill: #3f7fae; } /* encoding: sea */
</style>
