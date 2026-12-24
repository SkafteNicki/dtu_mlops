<!-- Tensors of rank 0 to 4, all from today's Rock-Paper-Scissors exercise. -->
<script setup lang="ts">
import batch from '../images/batch.jpg'
import blue from '../images/rock-b.jpg'
import green from '../images/rock-g.jpg'
import grey from '../images/rock-grey.jpg'
import red from '../images/rock-r.jpg'

const SCORES = [
  ['paper', '−0.4'],
  ['rock', '2.3'],
  ['scissors', '0.1'],
]
</script>

<template>
  <svg class="tensors" viewBox="0 0 716 412" role="img" aria-label="Rank 0: a loss. Rank 1: three class scores. Rank 2: one colour channel. Rank 3: an image. Rank 4: a batch of 32 images.">
    <g transform="translate(20 0)">
      <rect class="cell" x="0" y="42" width="96" height="58" />
      <text class="num" x="48" y="72">0.43</text>
      <text class="what" x="48" y="146">the loss</text>
      <text class="shape" x="48" y="171">[]</text>
    </g>
    <g transform="translate(190 0)">
      <g v-for="([c, s], i) in SCORES" :key="c">
        <rect class="cell" x="70" :y="4 + i * 42" width="80" height="42" />
        <text class="cls" x="60" :y="25 + i * 42">{{ c }}</text>
        <text class="num small" x="110" :y="26 + i * 42">{{ s }}</text>
      </g>
      <text class="what" x="92" y="146">one score per class</text>
      <text class="shape" x="92" y="171">[3]</text>
    </g>
    <g transform="translate(470 0)">
      <image :href="grey" x="0" y="2" width="128" height="128" />
      <rect class="frame" x="0" y="2" width="128" height="128" />
      <text class="what left" x="146" y="54">one colour</text>
      <text class="what left" x="146" y="76">channel</text>
      <text class="shape left" x="146" y="103">[64, 64]</text>
    </g>
    <g transform="translate(44 200)">
      <g v-for="(src, i) in [blue, green, red]" :key="i">
        <image :href="src" :x="52 - i * 26" :y="i * 13" width="132" height="132" />
        <rect class="frame" :x="52 - i * 26" :y="i * 13" width="132" height="132" />
      </g>
      <text class="what" x="92" y="177">an image</text>
      <text class="shape" x="92" y="199">[3, 64, 64]</text>
    </g>
    <g transform="translate(340 200)">
      <image :href="batch" width="312" height="156" />
      <rect class="frame hot" width="312" height="156" />
      <text class="what hot" x="156" y="177">a batch of 32 images</text>
      <text class="shape" x="156" y="199">[32, 3, 64, 64]</text>
    </g>
  </svg>
</template>

<style scoped>
.tensors {
  overflow: visible;
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  text-anchor: middle;
  dominant-baseline: central;
}
.cell {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.num {
  font-family: var(--font-mono);
  font-size: 25px;
  font-weight: 600;
}
.num.small {
  font-size: 20px;
}
.cls {
  fill: var(--muted);
  font-size: 18px;
  text-anchor: end;
}
.what {
  font-weight: 600;
}
.shape {
  fill: var(--muted);
  font-family: var(--font-mono);
  font-size: 18px;
}
.left {
  text-anchor: start;
}
.frame {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
}
.frame.hot {
  stroke: var(--accent);
  stroke-width: 3px;
}
.what.hot {
  fill: var(--accent);
}
</style>
