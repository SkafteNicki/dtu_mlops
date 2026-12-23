<!-- The generated "Machine Learning operations engineer" of the old deck, drawn: buff, locked in, many screens. -->
<script setup lang="ts">
const LINES = [
  [70, 44, 90, 58, 30], [40, 88, 62, 24, 76], [82, 30, 54, 90, 46], [28, 64, 80, 40, 92],
]
</script>

<template>
  <svg class="desk" viewBox="0 0 875 352" role="img" aria-label="A very muscular robot with a headset in front of eight screens">
    <g v-for="i in 8" :key="i" :transform="`translate(${[0, 180, 512, 692][(i - 1) % 4]} ${i > 4 ? 134 : 2})`" class="screen">
      <rect width="170" height="120" rx="6" />
      <g v-if="i % 3 !== 0"><rect v-for="(w, k) in LINES[i % 4]" :key="k" class="code" :class="{ hot: (i + k) % 6 === 0 }" :x="14 + (k % 2) * 12" :y="16 + k * 19" :width="w * 1.25" height="8" rx="3" /></g>
      <path v-else class="plot" :class="{ red: i === 6 }" d="M12,96 L36,82 L58,88 L80,54 L104,62 L126,30 L156,22" />
    </g>
    <g transform="translate(270 0) scale(1.68)">
      <!-- the muscles go behind the robot -->
      <g class="buff">
        <path d="M54,142 Q22,120 2,140 Q-22,152 -14,184 Q-2,206 22,196 Q46,190 58,170 z" />
        <path d="M146,142 Q178,120 198,140 Q222,152 214,184 Q202,206 178,196 Q154,190 142,170 z" />
        <path class="line" d="M-2,160 Q12,148 26,160 M202,160 Q188,148 174,160" />
      </g>
      <Robot bare mood="angry" arms="hips" />
      <path class="set" d="M38,62 Q40,20 100,20 Q160,20 162,62 M40,96 Q44,122 78,118" />
      <circle class="mic" cx="80" cy="117" r="6" />
    </g>
    <rect class="table" x="0" y="302" width="875" height="50" rx="4" />
    <rect class="keys" x="330" y="312" width="212" height="24" rx="4" />
    <path class="mug" d="M596,292 h34 v36 h-34 z M630,300 q16,0 16,11 q0,10 -16,10" />
  </svg>
</template>

<style scoped>
.desk {
  display: block;
  width: 100%;
}
.screen > rect {
  fill: #101314; /* encoding: terminal background */
  stroke: var(--outline);
  stroke-width: 4px;
}
.code {
  fill: #6f7b80; /* encoding: code on a screen */
}
.code.hot {
  fill: var(--accent);
}
.plot {
  fill: none;
  stroke: #7fb77e; /* encoding: a healthy metric */
  stroke-width: 5px;
}
.plot.red {
  stroke: var(--accent);
}
.buff path {
  fill: var(--robot);
  stroke: var(--robot-edge);
  stroke-width: 3.5px;
}
.buff .line {
  fill: none;
}
.set {
  fill: none;
  stroke: var(--robot-edge);
  stroke-width: 6px;
}
.mic {
  fill: var(--robot-edge);
}
.table {
  fill: var(--outline);
}
.keys {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 2px;
}
.mug {
  fill: var(--ink);
  stroke: var(--ink);
  stroke-width: 4px;
}
</style>
