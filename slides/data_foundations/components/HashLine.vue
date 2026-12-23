<!-- Each image picks its own split: sha256 of the bytes, modulo 100. Real hashes of real files. -->
<script setup lang="ts">
import paper from '../images/hand-paper.jpg'
import purple from '../images/twin-2b.jpg'
import rock from '../images/hand-rock.jpg'
import scissors from '../images/hand-scissors.jpg'

const HANDS = [
  { src: scissors, alt: 'scissors', hash: '1d7c839a…', n: 5, x: 0 },
  { src: rock, alt: 'rock', hash: 'aaafbd5e…', n: 52, x: 225 },
  { src: paper, alt: 'paper', hash: '674fd5f2…', n: 86, x: 450 },
  { src: purple, alt: 'paper', hash: '51910bfb…', n: 95, x: 675 },
]
const W = 877
const at = (n: number) => ((n + 0.5) / 100) * W
</script>

<template>
  <svg viewBox="0 0 877 330" role="img" aria-label="Four images, their sha256 hash modulo 100, and the split that number falls in">
    <g v-for="h in HANDS" :key="h.hash">
      <image :href="h.src" :x="h.x" y="0" width="112" height="112" :aria-label="h.alt" />
      <text class="hash" :x="h.x" y="134">{{ h.hash }}</text>
      <text class="mod" :x="h.x + 126" y="58">{{ h.n }}</text>
      <path class="line" :d="`M${h.x + 56},150 C${h.x + 56},205 ${at(h.n)},185 ${at(h.n)},236`" />
      <circle :cx="at(h.n)" cy="238" r="7" />
    </g>
    <rect class="train" x="0" y="250" :width="0.8 * W - 3" height="50" />
    <rect class="val" :x="0.8 * W" y="250" :width="0.1 * W - 3" height="50" />
    <rect class="test" :x="0.9 * W" y="250" :width="0.1 * W" height="50" />
    <text class="split" :x="0.4 * W" y="275">train</text>
    <text class="split" :x="0.85 * W" y="275">val</text>
    <text class="split on" :x="0.95 * W" y="275">test</text>
    <text class="tick" x="0" y="318">0</text>
    <text class="tick mid" :x="0.8 * W" y="318">80</text>
    <text class="tick mid" :x="0.9 * W" y="318">90</text>
    <text class="tick end" :x="W" y="318">100</text>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.hash {
  fill: var(--muted);
  font-family: var(--font-mono);
  font-size: 17px;
}
.mod {
  fill: var(--accent);
  font-size: 48px;
  font-weight: 700;
}
.line {
  fill: none;
  stroke: var(--accent);
  stroke-width: 2.5px;
}
circle {
  fill: var(--accent);
}
.train,
.val {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.test {
  fill: var(--accent);
}
.split {
  font-size: 23px;
  font-weight: 600;
  text-anchor: middle;
}
.on {
  fill: var(--on-accent);
}
.tick {
  fill: var(--muted);
  font-size: 18px;
}
.mid {
  text-anchor: middle;
}
.end {
  text-anchor: end;
}
</style>
