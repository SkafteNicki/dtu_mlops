<!-- Cover: the robot enjoys its cloud (which is made of servers) and has not looked at the bill. -->
<script setup lang="ts">
// $0.559 per hour is the course's own GPU VM; a week of it is 168 x 0.559.
const LINES = [
  ['1 VM, 1 hour', '$0.56'],
  ['1 VM, 1 hour', '$0.56'],
  ['1 VM, forgotten', '$93.91'],
]
</script>

<template>
  <svg class="cover-scene" viewBox="0 0 520 480" role="img" aria-label="A happy robot on a cloud full of servers; a long bill hangs out of the cloud">
    <g transform="translate(150 0) scale(0.86)"><Robot bare mood="happy" arms="up" /></g>
    <!-- the bill, printed out of the bottom of the cloud -->
    <g class="bill">
      <path d="M224,322 H500 V464 l-12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 -12,-10 -12,10 z" />
      <g v-for="([what, price], i) in LINES" :key="i">
        <text class="item" x="238" :y="370 + i * 24">{{ what }}</text>
        <text class="item end" x="486" :y="370 + i * 24" :class="{ hot: i === 2 }">{{ price }}</text>
      </g>
      <text class="item thanks" x="362" y="449">THANK YOU FOR RENTING</text>
    </g>
    <path
      class="cloud"
      d="M96,342 C36,342 18,272 74,254 C62,206 118,180 152,208 C176,176 262,172 290,206 C334,172 404,196 398,246 C470,244 478,342 410,342 Z"
    />
    <g v-for="(x, r) in [118, 196, 274, 352]" :key="x" class="rack">
      <rect :x="x" y="240" width="58" height="84" rx="4" />
      <g v-for="n in 4" :key="n">
        <rect class="unit" :x="x + 6" :y="228 + n * 19" width="46" height="13" rx="2" />
        <circle class="led" :class="{ on: (n * 3 + r) % 4 === 0 }" :cx="x + 45" :cy="234.5 + n * 19" r="2.6" />
      </g>
    </g>
  </svg>
</template>

<style scoped>
.cover-scene {
  display: block;
  width: 100%;
  max-height: 27rem;
}
.cloud {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 4px;
  stroke-linejoin: round;
}
.rack rect {
  fill: var(--paper);
  stroke: var(--outline);
  stroke-width: 2px;
}
.rack .unit {
  fill: var(--surface);
  stroke-width: 1.5px;
}
.led {
  fill: var(--outline);
}
.led.on {
  fill: var(--accent);
}
.bill path {
  fill: var(--ink);
}
.item {
  fill: var(--paper);
  font-family: var(--font-mono);
  font-size: 17px;
}
.end {
  text-anchor: end;
}
.hot {
  font-weight: 700;
}
.thanks {
  font-size: 16.5px;
  font-weight: 700;
  text-anchor: middle;
}
</style>
