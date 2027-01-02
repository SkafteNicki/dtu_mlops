<!-- The three hands, and which one beats which. -->
<template>
  <svg class="play" viewBox="0 0 870 312" role="img" aria-label="Rock beats scissors, scissors beat paper, paper beats rock">
    <defs>
      <marker id="play-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path class="tip" d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <g v-for="(k, i) in ['rock', 'scissors', 'paper']" :key="k" :transform="`translate(${50 + i * 320} 2) scale(1.66)`">
      <Hand bare :kind="k" />
    </g>
    <g v-for="(k, i) in ['rock', 'scissors', 'paper']" :key="k"><text class="name" :x="133 + i * 320" y="256">{{ k }}</text></g>
    <g v-for="x in [235, 545]" :key="x">
      <path class="beats" :d="`M${x},124 H${x + 100}`" />
      <text class="lab" :x="x + 48" y="106">beats</text>
    </g>
    <path class="beats" d="M773,268 V280 Q773,296 757,296 H149 Q133,296 133,280 V270" />
    <text class="lab" x="293" y="288">beats</text>
  </svg>
</template>

<style scoped>
.play {
  display: block;
  width: 100%;
}
.beats {
  fill: none;
  stroke: var(--ink);
  stroke-width: 4px;
  marker-end: url(#play-arrow);
}
.tip {
  fill: var(--ink);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
}
.name {
  font-size: 27px;
  font-weight: 600;
}
.lab {
  fill: var(--muted);
  font-size: 21px;
}
</style>
