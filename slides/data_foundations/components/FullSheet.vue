<!-- The last rows of an .xls sheet, and the rows that did not fit falling off the edge. -->
<script setup lang="ts">
const ROWS = [65531, 65532, 65533, 65534, 65535, 65536]
const LOST = [
  [70, 292, -5],
  [250, 306, 6],
  [120, 338, 4],
  [300, 352, -7],
]
</script>

<template>
  <svg viewBox="0 0 500 392" role="img" aria-label="A spreadsheet that ends at row 65,536. The rows after it fall off.">
    <rect class="win" x="1" y="1" width="498" height="262" rx="6" />
    <rect class="bar" x="1" y="1" width="498" height="36" rx="6" />
    <text class="file" x="16" y="20">positive_tests.xls</text>
    <g v-for="(r, i) in ROWS" :key="r" :transform="`translate(0 ${38 + i * 37})`">
      <path class="grid" d="M1,37 H499" />
      <text class="row" x="92" y="19" :class="{ last: i === 5 }">{{ r.toLocaleString('en-US') }}</text>
      <rect class="cell" x="122" y="12" :width="92 - (i % 3) * 14" height="13" rx="3" />
      <rect class="cell" x="248" y="12" :width="60 + (i % 2) * 24" height="13" rx="3" />
      <rect class="cell" x="374" y="12" :width="96 - (i % 4) * 12" height="13" rx="3" />
    </g>
    <path class="grid" d="M106,37 V262 M232,37 V262 M358,37 V262" />
    <path class="edge" d="M0,263 H500" />
    <g v-for="([x, y, a], i) in LOST" :key="i" class="lost" :transform="`translate(${x} ${y}) rotate(${a})`">
      <rect class="strip" width="170" height="24" rx="3" />
      <rect class="cell" x="10" y="7" width="44" height="10" rx="3" />
      <rect class="cell" x="66" y="7" width="34" height="10" rx="3" />
      <rect class="cell" x="112" y="7" width="46" height="10" rx="3" />
    </g>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
.win {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.bar {
  fill: #217346; /* encoding: the green of a spreadsheet */
}
.file {
  fill: #ffffff; /* encoding: white on the green bar */
  font-family: var(--font-mono);
  font-size: 17px;
  font-weight: 700;
  dominant-baseline: central;
}
.grid {
  fill: none;
  stroke: var(--outline);
  stroke-width: 1px;
}
.row {
  fill: var(--muted);
  font-family: var(--font-mono);
  font-size: 18px;
  text-anchor: end;
  dominant-baseline: central;
}
.last {
  fill: var(--accent);
  font-weight: 700;
}
.cell {
  fill: var(--outline);
}
.edge {
  stroke: var(--accent);
  stroke-width: 5px;
}
.strip {
  fill: var(--paper);
  stroke: var(--accent);
  stroke-width: 2px;
}
.lost .cell {
  fill: var(--accent);
}
</style>
