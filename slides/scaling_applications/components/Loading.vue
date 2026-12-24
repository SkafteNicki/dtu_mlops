<!-- A loading screen: the city stands ready, the bar does not move. -->
<script setup lang="ts">
const T = [
  [0, 70], [46, 110], [90, 84], [130, 146], [176, 96], [222, 128], [270, 74], [312, 160], [356, 104], [400, 88], [444, 134], [490, 78],
]
</script>

<template>
  <svg class="load" viewBox="0 0 530 262" role="img" aria-label="A loading screen in front of a skyline at night. The bar is stuck and the clock says 5 minutes 58.">
    <rect class="screen" width="530" height="262" rx="10" />
    <circle class="moon" cx="452" cy="50" r="19" />
    <g v-for="([x, h], i) in T" :key="i">
      <rect class="house" :x="x + 2" :y="196 - h" width="40" :height="h" />
      <rect v-for="k in Math.floor(h / 26)" :key="k" class="win" :x="x + 9 + ((i + k) % 2) * 15" :y="196 - h + k * 24 - 14" width="10" height="11" />
    </g>
    <rect class="panel" y="196" width="530" height="66" />
    <text x="20" y="215">LOADING ONLINE</text><text class="end" x="510" y="215">5:58</text>
    <rect class="track" x="20" y="234" width="490" height="13" /><rect class="bar" x="20" y="234" width="150" height="13" />
  </svg>
</template>

<style scoped>
.load {
  display: block;
  width: 100%;
}
.screen {
  fill: #1b2233; /* encoding: a night sky on a screen */
  stroke: var(--outline);
  stroke-width: 3px;
}
.moon,
.win {
  fill: #e8d9a0; /* encoding: light in the night */
}
.house {
  fill: #37415a; /* encoding: houses at night */
}
.panel {
  fill: #0f131d; /* encoding: a loading screen */
}
.track {
  fill: #37415a; /* encoding: a loading bar */
}
.bar {
  fill: var(--robot);
}
text {
  fill: #ffffff; /* encoding: text on a screen */
  font-family: var(--font-mono);
  font-size: 21px;
  font-weight: 700;
  dominant-baseline: central;
}
.end {
  text-anchor: end;
}
</style>
