<!-- Cover: every light on the dashboard is green, and the model calls a rock scissors. -->
<script setup lang="ts">
import rock from '../images/real-rock.jpg'

const TILES = [
  { x: 28, label: 'status', value: '200 OK' },
  { x: 182, label: 'crashes', value: '0' },
]
</script>

<template>
  <svg class="cover-scene" viewBox="0 0 520 500" role="img" aria-label="A proud robot in front of a dashboard where everything is fine. Somebody shows it a photo of a fist. The robot says: scissors! A sticky note on the dashboard says: accuracy, check later.">
    <!-- the dashboard on the wall -->
    <rect class="screen" x="10" y="10" width="500" height="178" rx="12" />
    <g v-for="t in TILES" :key="t.label">
      <rect class="tile" :x="t.x" y="30" width="142" height="138" rx="7" />
      <text class="label" :x="t.x + 71" y="53">{{ t.label }}</text>
      <text class="value" :x="t.x + 71" y="92">{{ t.value }}</text>
      <circle class="ok" :cx="t.x + 71" cy="138" r="17" />
      <path class="tick" :d="`M${t.x + 63},138 l6,7 l11,-13`" />
    </g>
    <rect class="tile" x="336" y="30" width="156" height="138" rx="7" />
    <text class="label" x="414" y="53">accuracy</text>
    <g transform="rotate(-5 414 112)">
      <rect class="note" x="354" y="70" width="120" height="86" />
      <text class="hand" x="414" y="100">check</text>
      <text class="hand" x="414" y="128">this later</text>
    </g>
    <!-- the model -->
    <g transform="translate(20 222)"><Robot bare mood="smug" arms="hips" /></g>
    <!-- what it says -->
    <path class="bubble" d="M206,214 H342 Q358,214 358,230 V264 Q358,280 342,280 H236 L204,300 L212,278 Q198,274 198,262 V230 Q198,214 206,214 Z" />
    <text class="say" x="278" y="248">Scissors!</text>
    <!-- a stranger with a phone -->
    <g transform="rotate(5 430 350)">
      <rect class="phone" x="374" y="216" width="122" height="214" rx="16" />
      <clipPath id="cover-photo"><rect x="384" y="236" width="102" height="164" /></clipPath>
      <image :href="rock" x="294" y="236" width="246" height="164" clip-path="url(#cover-photo)" preserveAspectRatio="xMidYMid slice" />
      <circle class="button" cx="435" cy="415" r="7" />
    </g>
    <path class="floor" d="M10,470 H510" />
    <text class="credit" x="510" y="489">Photo: Julien de la Bruère-Terreault, CC BY-SA 4.0</text>
  </svg>
</template>

<style scoped>
.cover-scene {
  display: block;
  width: 100%;
  max-height: 29rem;
  overflow: visible;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.screen {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 3px;
}
.tile {
  fill: var(--paper);
  stroke: var(--line);
  stroke-width: 2px;
}
.label {
  fill: var(--muted);
  font-size: 19px;
}
.value {
  font-size: 34px;
  font-weight: 700;
}
.ok {
  fill: #2f9e58; /* encoding: green light */
}
.tick {
  fill: none;
  stroke: #ffffff; /* encoding: tick on a green light */
  stroke-width: 5px;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.note {
  fill: #f5d75c; /* encoding: sticky note */
}
.hand {
  fill: #1a1718; /* encoding: pen on a sticky note */
  font-size: 24px;
  font-weight: 600;
}
.bubble {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.say {
  font-size: 30px;
  font-weight: 600;
}
.phone {
  fill: #35302e; /* encoding: phone */
  stroke: var(--outline);
  stroke-width: 3px;
}
.button {
  fill: var(--outline);
}
.credit {
  fill: var(--muted);
  font-size: 16px;
  text-anchor: end;
}
.floor {
  stroke: var(--outline);
  stroke-width: 3px;
}
</style>
