<!-- Google's landing-zone pyramid: the technology stack is cake, the landing zone under it is broccoli. -->
<script setup lang="ts">
const CAKE = ['Compute', 'Storage', 'Data analytics', 'Machine learning', 'Containers']
const BROCCOLI = ['Cloud Identity', 'Cloud IAM', 'Networking', 'Monitoring', 'Billing']
</script>

<template>
  <svg class="pyramid" viewBox="0 0 880 404" role="img" aria-label="A pyramid: your model on top, the technology stack in the middle (cake), the landing zone at the bottom (broccoli)">
    <path class="tier top" d="M366,4 L426,108 H306 z" />
    <path class="tier" d="M300,118 H432 L508,250 H224 z" />
    <path class="tier base" d="M218,260 H514 L594,398 H138 z" />
    <text class="big" x="366" y="88">model</text>
    <g v-for="(s, i) in CAKE" :key="s">
      <rect class="chip" :x="2 + i * 147" y="157" width="143" height="58" rx="4" />
      <text :x="73.5 + i * 147" y="192">{{ s }}</text>
    </g>
    <g v-for="(s, i) in BROCCOLI" :key="s">
      <rect class="chip" :x="2 + i * 147" y="302" width="143" height="58" rx="4" />
      <text :x="73.5 + i * 147" y="337">{{ s }}</text>
    </g>
    <text class="food" x="812" y="236">want to do</text>
    <text class="food" x="812" y="396">have to do</text>
    <!-- cake -->
    <g transform="translate(748 122)">
      <path d="M4,36 L96,14 L118,36 V82 H4 z" fill="#f3d9a4" /><!-- encoding: sponge -->
      <path d="M4,36 L96,14 L118,36 z" fill="#fff6ea" /><!-- encoding: cream -->
      <path d="M4,36 H118 V46 q-8,10 -16,0 q-8,12 -18,0 q-8,8 -16,0 q-10,14 -20,0 q-8,8 -16,0 q-8,10 -16,0 q-8,6 -16,0 z" fill="#fff6ea" /><!-- encoding: cream -->
      <rect x="4" y="58" width="114" height="8" fill="#c92f39" /><!-- encoding: jam -->
      <circle cx="80" cy="14" r="11" fill="#c92f39" /><!-- encoding: cherry -->
      <path d="M82,5 q4,-14 16,-16" fill="none" stroke="#4d7a3a" stroke-width="3" /><!-- encoding: stalk -->
    </g>
    <!-- broccoli -->
    <g transform="translate(757 262)">
      <path d="M42,48 L30,30 L44,36 L50,24 L60,36 L74,28 L64,50 L66,100 H42 z" fill="#a9c77c" /><!-- encoding: stem -->
      <g fill="#4d8a3a"><!-- encoding: florets -->
        <circle cx="22" cy="34" r="19" /><circle cx="42" cy="17" r="20" /><circle cx="68" cy="16" r="20" /><circle cx="88" cy="34" r="19" /><circle cx="55" cy="33" r="17" />
      </g>
      <g fill="#6aa84f"><!-- encoding: floret highlights -->
        <circle cx="17" cy="28" r="6" /><circle cx="38" cy="10" r="7" /><circle cx="66" cy="9" r="7" /><circle cx="86" cy="28" r="6" />
      </g>
    </g>
  </svg>
</template>

<style scoped>
.pyramid {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 17.5px;
  font-weight: 500;
  text-anchor: middle;
}
.big {
  fill: var(--on-accent);
  font-size: 22px;
  font-weight: 700;
}
.tier {
  fill: var(--line);
}
.top {
  fill: var(--accent);
}
.base {
  fill: var(--outline);
}
.chip {
  fill: var(--paper);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.food {
  font-size: 24px;
  font-weight: 700;
}
</style>
