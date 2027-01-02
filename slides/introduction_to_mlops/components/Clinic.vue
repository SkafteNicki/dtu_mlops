<!-- The screening in the clinic as four stations. `step` reveals what went wrong at each of them. -->
<script setup lang="ts">
const props = withDefaults(defineProps<{ step?: number }>(), { step: 0 })
const on = (n: number) => props.step >= n
</script>

<template>
  <svg class="clinic" viewBox="0 0 875 372" role="img" aria-label="The room, the photo, the upload and the answer">
    <!-- 1 the room -->
    <g class="panel" :class="{ bad: on(1) }">
      <rect x="2" y="2" width="203" height="216" rx="6" />
      <path v-if="on(1)" class="beam" d="M66,44 L24,180 H183 L141,44 z" />
      <path class="lamp" d="M103,3 V22 M62,44 q0,-22 41,-22 q41,0 41,22 z" />
      <g transform="translate(26 96)"><mdi-account x="0" y="0" width="84" height="84" /></g>
      <g transform="translate(100 104)"><mdi-camera x="0" y="0" width="74" height="74" class="flip" /></g>
      <path class="table" d="M22,180 H185" />
      <text class="name" x="103" y="205">The room</text>
    </g>
    <!-- 2 the photo -->
    <g class="panel" :class="{ bad: on(2) }" transform="translate(224 0)">
      <rect x="2" y="2" width="203" height="216" rx="6" />
      <g transform="translate(103 98)">
        <Fundus :bad="on(2)" />
      </g>
      <text class="name" x="103" y="205">The photo</text>
    </g>
    <!-- 3 the upload -->
    <g class="panel" :class="{ bad: on(3) }" transform="translate(448 0)">
      <rect x="2" y="2" width="203" height="216" rx="6" />
      <mdi-cloud-upload x="52" y="14" width="102" height="102" />
      <rect class="bar" x="28" y="134" width="150" height="24" rx="4" />
      <rect class="fillbar" x="31" y="137" :width="on(3) ? 34 : 144" height="18" rx="2" />
      <text class="name" x="103" y="205">The internet</text>
    </g>
    <!-- 4 the answer -->
    <g class="panel" :class="{ bad: on(4) }" transform="translate(672 0)">
      <rect x="2" y="2" width="199" height="216" rx="6" />
      <g transform="translate(42 34) scale(0.59)"><Robot bare :mood="on(4) ? 'dead' : 'happy'" arms="down" /></g>
      <text class="name" x="101" y="205">The answer</text>
    </g>
    <!-- arrows between the panels -->
    <path v-for="x in [206, 430, 654]" :key="x" class="arrow" :d="`M${x + 2},110 h11 m-6,-7 l8,7 l-8,7`" />
    <!-- what went wrong -->
    <g class="say">
      <text v-if="step === 0" class="ask" x="437" y="308">A nurse takes the photo. What can go wrong?</text>
      <g v-if="on(1)"><text class="num" x="2" y="258">2 of 11</text><text x="2" y="292">clinics can make a</text><text x="2" y="316">room dark. The light</text><text x="2" y="340">mostly stays on.</text></g>
      <g v-if="on(2)"><text class="num" x="226" y="258">21%</text><text x="226" y="292">of the photos are</text><text x="226" y="316">rejected: 393 of 1,838</text><text x="226" y="340">in six months.</text></g>
      <g v-if="on(3)"><text class="num" x="450" y="258">60-90 s</text><text x="450" y="292">for some uploads. One</text><text x="450" y="316">outage: 100 patients</text><text x="450" y="340">that day, not 200.</text></g>
      <g v-if="on(4)"><text class="num" x="674" y="258">“Go see a</text><text class="num" x="674" y="289">specialist.”</text><text x="674" y="322">The one they don’t</text><text x="674" y="346">have.</text></g>
    </g>
  </svg>
</template>

<style scoped>
.clinic {
  display: block;
  width: 100%;
}
.panel > rect:first-child {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.bad > rect:first-child {
  stroke: var(--accent);
  stroke-width: 3px;
}
.panel svg {
  color: var(--ink);
}
.flip {
  color: var(--muted);
}
.lamp {
  fill: var(--ink);
  stroke: var(--ink);
  stroke-width: 4px;
}
.beam {
  fill: #f1d789; /* encoding: lamp light */
  opacity: 0.55;
}
.table {
  stroke: var(--ink);
  stroke-width: 5px;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
}
.name {
  font-size: 21px;
  font-weight: 600;
  text-anchor: middle;
}
.num {
  fill: var(--accent);
  font-size: 32px;
  font-weight: 700;
}
.bar {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 2px;
}
.fillbar {
  fill: var(--ink);
}
.bad .fillbar {
  fill: var(--accent);
}
.arrow {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
}
.ask {
  font-size: 34px;
  font-weight: 600;
  text-anchor: middle;
}
</style>
