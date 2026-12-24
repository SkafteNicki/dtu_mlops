<!-- The monitored system of today's exercises, one part per click, ending with the person who gets the alarm. -->
<script setup lang="ts">
defineProps<{ step: number }>()
</script>

<template>
  <svg class="system" viewBox="0 0 876 400" role="img" aria-label="A stranger asks the API. Prometheus collects numbers from it and Grafana draws them. The API stores photos and answers in the production window. A drift job compares the window with the reference data and sends its numbers to Prometheus. Grafana sends an alarm to an unhappy stick figure.">
    <defs>
      <marker id="ms-tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="13" markerHeight="13" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,5 L0,10 z" /></marker>
      <marker id="ms-red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="16" markerHeight="16" markerUnits="userSpaceOnUse" orient="auto"><path class="tip" d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <!-- 0: the app -->
    <rect class="phone" x="11" y="14" width="50" height="88" rx="8" />
    <text class="muted" x="36" y="120">stranger</text>
    <path class="arrow" d="M71,42 H186" />
    <path class="arrow" d="M186,78 H71" />
    <text x="124" y="26">photo</text>
    <text x="124" y="96">“rock”</text>
    <rect class="box" x="190" y="14" width="180" height="88" rx="8" />
    <text class="name" x="280" y="46">your API</text>
    <text class="muted" x="280" y="75">and the model</text>
    <!-- 1: Prometheus -->
    <g v-if="step > 0">
      <path class="arrow" d="M280,160 V106" />
      <text class="left" x="294" y="133">reads /metrics</text>
      <rect class="box" x="190" y="164" width="180" height="80" rx="8" />
      <text class="name" x="280" y="193">Prometheus</text>
      <text class="muted" x="280" y="220">keeps the numbers</text>
    </g>
    <!-- 2: Grafana -->
    <g v-if="step > 1">
      <path class="arrow" d="M280,304 V248" />
      <text class="left" x="294" y="277">asks</text>
      <rect class="box" x="190" y="308" width="180" height="80" rx="8" />
      <text class="name" x="280" y="337">Grafana</text>
      <text class="muted" x="280" y="364">draws the graphs</text>
    </g>
    <!-- 3: the window -->
    <g v-if="step > 2">
      <path class="arrow" d="M374,58 H526" />
      <text x="449" y="40">every photo</text>
      <path class="box" d="M530,26 a75,13 0 0 1 150,0 V90 a75,13 0 0 1 -150,0 z" />
      <path class="rim" d="M530,26 a75,13 0 0 0 150,0" />
      <text class="name" x="605" y="58">window</text>
      <text class="muted" x="605" y="82">what comes in</text>
    </g>
    <!-- 4: the drift job -->
    <g v-if="step > 3">
      <path class="box" d="M716,26 a75,13 0 0 1 150,0 V90 a75,13 0 0 1 -150,0 z" />
      <path class="rim" d="M716,26 a75,13 0 0 0 150,0" />
      <text class="name" x="791" y="58">reference</text>
      <text class="muted" x="791" y="82">what it learned</text>
      <path class="arrow" d="M605,106 V160 M791,106 V204 H684" />
      <rect class="box" x="530" y="164" width="150" height="80" rx="8" />
      <text class="name" x="605" y="193">drift job</text>
      <text class="muted" x="605" y="220">same photos?</text>
      <path class="arrow" d="M526,204 H374" />
      <text x="450" y="186">numbers</text>
      <text class="muted" x="450" y="224">via Pushgateway</text>
    </g>
    <!-- 5: the alarm -->
    <g v-if="step > 4">
      <path class="arrow red" d="M374,348 H556" />
      <text class="alarm" x="462" y="328">03:12</text>
      <g class="stick" transform="translate(596 288)">
        <circle cx="0" cy="18" r="16" />
        <path d="M0,34 V72 M0,72 L-15,102 M0,72 L15,102 M0,46 L-22,58 L-28,42 M0,46 L22,64 M-7,26 Q0,19 7,26" />
        <circle class="eye" cx="-6" cy="15" r="2" />
        <circle class="eye" cx="6" cy="15" r="2" />
      </g>
      <path class="bubble" d="M652,276 H852 Q866,276 866,290 V334 Q866,348 852,348 H652 Q638,348 638,334 V326 L622,314 L638,308 V290 Q638,276 652,276 Z" />
      <text x="752" y="299">So I did all this</text>
      <text x="752" y="325">to wake myself up?</text>
    </g>
  </svg>
</template>

<style scoped>
.system {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 18px;
  text-anchor: middle;
  dominant-baseline: central;
}
.name {
  font-size: 23px;
  font-weight: 700;
}
.muted {
  fill: var(--muted);
}
.left {
  text-anchor: start;
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.rim {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
}
.phone {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 3px;
}
.arrow {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2.5px;
  marker-end: url(#ms-tip);
}
.arrow.red {
  stroke: var(--accent);
  stroke-width: 4px;
  marker-end: url(#ms-red);
}
marker path {
  fill: var(--ink);
}
marker .tip {
  fill: var(--accent);
}
.alarm {
  fill: var(--accent);
  font-size: 26px;
  font-weight: 700;
}
.stick circle,
.stick path {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linecap: round;
}
.stick .eye {
  fill: var(--ink);
  stroke: none;
}
.bubble {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 2px;
}
</style>
