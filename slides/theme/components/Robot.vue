<!--
  The course robot: a small model that means well. Use it for covers and comic strips.

    <Robot />                                            happy, arms down
    <Robot mood="worried" arms="shrug" :size="220" />    size is the height in px
    <Robot mood="smug" arms="point" flip badge="99.7%"/> mirrored; the badge text stays readable

  mood: happy | smug | worried | sad | dead | asleep | angry | love | surprised
  arms: down | up | shrug | point | hips | hold (hands together in front, for the `hold` slot)
  Slot `hold`: SVG drawn in the hands, around the origin (0,0), about 70 units wide.
  Inside another <svg>, wrap it in <g transform> and pass `bare` to get a <g> in a 200 x 250 box.
-->
<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{ mood?: string; arms?: string; size?: number; flip?: boolean; badge?: string; bare?: boolean }>(),
  { mood: 'happy', arms: 'down', size: 240, flip: false, badge: '', bare: false },
)

// Shoulders are at (52,150) and (148,150).
const ARMS: Record<string, [string, string]> = {
  down: ['M52,150 Q34,170 36,194', 'M148,150 Q166,170 164,194'],
  up: ['M52,150 Q24,140 20,104', 'M148,150 Q176,140 180,104'],
  shrug: ['M52,150 Q34,176 14,148', 'M148,150 Q166,176 186,148'],
  point: ['M52,150 Q34,170 36,194', 'M148,150 Q170,150 192,136'],
  hips: ['M52,150 Q22,166 54,190', 'M148,150 Q178,166 146,190'],
  hold: ['M52,150 Q44,192 80,188', 'M148,150 Q156,192 120,188'],
}
const HANDS: Record<string, [number, number][]> = {
  down: [[36, 198], [164, 198]],
  up: [[20, 99], [180, 99]],
  shrug: [[12, 143], [188, 143]],
  point: [[36, 198], [195, 134]],
  hips: [[55, 191], [145, 191]],
  hold: [[82, 188], [118, 188]],
}
const MOUTHS: Record<string, string> = {
  happy: 'M84,100 Q100,114 116,100',
  love: 'M84,100 Q100,114 116,100',
  smug: 'M86,105 Q104,109 116,98',
  worried: 'M84,106 Q92,99 100,105 T116,104',
  sad: 'M86,109 Q100,97 114,109',
  angry: 'M86,108 Q100,99 114,108',
  dead: 'M86,105 H114',
  asleep: 'M94,105 Q100,109 106,105',
  surprised: '',
}
const arm = computed(() => ARMS[props.arms] ?? ARMS.down)
const hands = computed(() => HANDS[props.arms] ?? HANDS.down)
const transform = computed(() => (props.flip ? 'translate(200 0) scale(-1 1)' : undefined))
</script>

<template>
  <component
    :is="bare ? 'g' : 'svg'"
    class="robot"
    v-bind="bare ? {} : { viewBox: '-4 -4 208 258', role: 'img', 'aria-label': `Robot, ${mood}` }"
    :style="bare ? {} : { height: `${size}px` }"
  >
    <g :transform="transform">
      <!-- legs -->
      <path class="limb" d="M82,204 V232 M118,204 V232" />
      <path class="foot" d="M66,240 q0,-12 14,-12 h8 v12 z M134,240 q0,-12 -14,-12 h-8 v12 z" />
      <!-- antenna -->
      <path class="limb thin" :d="mood === 'sad' || mood === 'dead' ? 'M100,34 Q102,16 122,18' : 'M100,34 V12'" />
      <circle class="bulb" :cx="mood === 'sad' || mood === 'dead' ? 124 : 100" :cy="mood === 'sad' || mood === 'dead' ? 19 : 9" r="8" />
      <!-- arms behind the body -->
      <g v-if="arms !== 'hold'">
        <path class="limb" :d="arm[0]" />
        <path class="limb" :d="arm[1]" />
        <circle v-for="(h, i) in hands" :key="i" class="hand" :cx="h[0]" :cy="h[1]" r="9" />
      </g>
      <!-- body and head -->
      <rect class="body" x="54" y="134" width="92" height="74" rx="16" />
      <rect class="ear" x="34" y="66" width="12" height="28" rx="5" />
      <rect class="ear" x="154" y="66" width="12" height="28" rx="5" />
      <rect class="head" x="44" y="34" width="112" height="92" rx="24" />
      <rect class="face" x="56" y="48" width="88" height="66" rx="16" />
      <!-- eyes -->
      <g v-if="mood === 'dead'" class="stroke">
        <path d="M72,68 l14,14 M86,68 l-14,14 M114,68 l14,14 M128,68 l-14,14" />
      </g>
      <g v-else-if="mood === 'asleep'" class="stroke"><path d="M70,78 q9,7 18,0 M112,78 q9,7 18,0" /></g>
      <g v-else-if="mood === 'love'" class="heart">
        <path v-for="x in [79, 121]" :key="x" :d="`M${x},88 c-18,-11 -11,-22 -4,-20 q3,1 4,4 q1,-3 4,-4 c7,-2 14,9 -4,20 z`" />
      </g>
      <g v-else class="eye">
        <circle cx="79" cy="77" :r="mood === 'surprised' ? 12 : 9.5" />
        <circle cx="121" cy="77" :r="mood === 'surprised' ? 12 : 9.5" />
        <rect v-if="mood === 'smug'" class="lid" x="66" y="64" width="70" height="11" />
      </g>
      <g v-if="mood === 'angry'" class="stroke"><path d="M68,60 l20,9 M132,60 l-20,9" /></g>
      <g v-if="mood === 'worried' || mood === 'sad'" class="stroke"><path d="M68,66 l16,-8 M132,66 l-16,-8" /></g>
      <circle v-if="mood === 'surprised'" class="eye" cx="100" cy="104" r="6" />
      <path v-else class="stroke" :d="MOUTHS[mood] ?? MOUTHS.happy" />
      <path v-if="mood === 'worried'" class="sweat" d="M150,44 q9,13 0,17 q-9,-4 0,-17 z" />
    </g>
    <!-- the badge is drawn outside the mirrored group -->
    <g v-if="badge">
      <rect class="plate" x="66" y="150" width="68" height="28" rx="5" />
      <text class="badge" data-visual-prop="badge" x="100" y="165">{{ badge }}</text>
    </g>
    <g v-else class="buttons"><circle cx="88" cy="164" r="5" /><circle cx="112" cy="164" r="5" /></g>
    <g v-if="arms === 'hold'" :transform="transform">
      <g transform="translate(100 176)"><slot name="hold" /></g>
      <path class="limb" :d="arm[0]" />
      <path class="limb" :d="arm[1]" />
      <circle v-for="(h, i) in hands" :key="i" class="hand" :cx="h[0]" :cy="h[1]" r="9" />
    </g>
    <text v-if="mood === 'asleep'" class="zzz" x="162" y="34">z z Z</text>
  </component>
</template>

<style scoped>
.robot {
  display: inline-block;
  overflow: visible;
}
.head,
.body {
  fill: var(--robot);
  stroke: var(--robot-edge);
  stroke-width: 3.5px;
}
.face {
  fill: #1d1a1b;
}
.ear,
.bulb,
.foot,
.hand {
  fill: var(--robot-metal);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.bulb {
  fill: var(--robot);
}
.limb {
  fill: none;
  stroke: var(--robot-metal);
  stroke-width: 10px;
  stroke-linecap: round;
}
.limb.thin {
  stroke-width: 5px;
}
.eye {
  fill: #ffffff;
}
.lid {
  fill: #1d1a1b;
}
.heart {
  fill: #ff6b74;
}
.stroke {
  fill: none;
  stroke: #ffffff;
  stroke-width: 5px;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.sweat {
  fill: #9fc9e8;
}
.plate {
  fill: #ffffff;
}
.badge {
  fill: #1a1718;
  font-family: var(--font-sans);
  font-size: 18px;
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: central;
}
.buttons {
  fill: #ffffff;
  opacity: 0.85;
}
.zzz {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 24px;
  font-weight: 600;
}
</style>
