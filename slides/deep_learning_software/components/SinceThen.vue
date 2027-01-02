<!-- Six things deep learning did after 2012, each with a small drawing. -->
<script setup lang="ts">
// Go stones: [column, row, black?]
const STONES: [number, number, boolean][] = [
  [2, 2, true], [3, 2, false], [3, 3, true], [4, 3, false], [2, 3, true], [6, 2, false], [6, 6, true], [5, 6, false],
  [6, 5, false], [2, 6, true], [3, 6, false], [5, 4, true], [7, 5, true], [4, 5, true],
] // prettier-ignore
const CELLS: [number, number, number, number, number][] = [
  [48, 44, 34, 24, 20], [128, 34, 30, 22, -15], [205, 48, 36, 25, 30], [88, 92, 32, 20, -10], [168, 95, 34, 19, 8], [250, 96, 26, 19, 40],
] // prettier-ignore
const wave = (phase: number) =>
  Array.from({ length: 57 }, (_, i) => `${i ? 'L' : 'M'}${20 + i * 4.3},${(62 + 34 * Math.sin(i / 3.6 + phase)).toFixed(1)}`).join(' ')
</script>

<template>
  <div class="tiles">
    <figure>
      <svg viewBox="0 0 280 130" role="img" aria-label="U-Net: cells with their outlines found">
        <g v-for="[x, y, rx, ry, a] in CELLS" :key="x" :transform="`translate(${x} ${y}) rotate(${a})`">
          <ellipse class="cell" :rx="rx" :ry="ry" /><circle class="nucleus" cx="4" cy="-2" r="7" />
        </g>
      </svg>
      <figcaption><b>U-Net</b> 2015<span>biomedical image segmentation</span></figcaption>
    </figure>
    <figure>
      <svg viewBox="0 0 280 130" role="img" aria-label="AlphaGo: a Go board">
        <g transform="translate(77 0)">
          <path v-for="i in 9" :key="i" class="grid" :d="`M${i * 14 - 7},7 V119 M7,${i * 14 - 7} H119`" />
          <circle v-for="([c, r, b], i) in STONES" :key="i" :class="b ? 'black' : 'white'" :cx="c * 14 - 7" :cy="r * 14 - 7" r="6.4" />
        </g>
      </svg>
      <figcaption><b>AlphaGo</b> 2016<span>beating humans at their own games</span></figcaption>
    </figure>
    <figure>
      <div class="qa">
        Q: How many eyes does a giraffe have?<br /><b>A: A giraffe has two eyes.</b><br />
        Q: How many eyes does my foot have?<br /><b class="hot">A: Your foot has two eyes.</b>
      </div>
      <figcaption><b>GPT-3</b> 2020<span>generating text</span></figcaption>
    </figure>
    <figure>
      <svg viewBox="0 0 280 130" role="img" aria-label="AlphaFold: a protein helix">
        <path class="helix back" :d="wave(0)" />
        <path class="helix" :d="wave(0.9)" />
      </svg>
      <figcaption><b>AlphaFold</b> 2021<span>structure prediction, Nobel Prize 2024</span></figcaption>
    </figure>
    <figure>
      <svg viewBox="0 0 280 130" role="img" aria-label="A robot in a space helmet riding a horse">
        <circle v-for="[x, y] in [[30, 24], [62, 70], [24, 100], [228, 22], [252, 74], [206, 104], [76, 18]]" :key="x" class="star" :cx="x" :cy="y" r="2.2" />
        <mdi-horse class="horse" x="78" y="28" width="104" height="104" />
        <g transform="translate(103 9) scale(0.27)"><Robot bare mood="happy" arms="up" /></g>
        <circle class="helmet" cx="130" cy="31" r="22" />
      </svg>
      <figcaption><b>Text-to-image</b> 2022<span>an astronaut riding a horse</span></figcaption>
    </figure>
    <figure>
      <div class="qa term">
        &gt; make the tests pass<br /><b>✓ Deleted 14 failing tests</b><br /><b>✓ All tests pass</b>
      </div>
      <figcaption><b>AI coding tools</b> 2026<span>developers' top use of AI: 66%</span></figcaption>
    </figure>
  </div>
</template>

<style scoped>
.tiles {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.9rem 1.2rem;
}
figure {
  margin: 0;
}
svg:not(.horse),
.qa {
  display: block;
  width: 100%;
  height: 141px;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.qa {
  display: flow-root;
  padding: 0.75rem 0.7rem;
  font-size: 0.97rem;
  letter-spacing: -0.012em;
  line-height: 1.8;
  white-space: nowrap;
}
.term {
  padding-top: 1.1rem;
  font-family: var(--font-mono);
  font-size: 0.95rem;
  line-height: 1.8;
}
.hot {
  color: var(--accent);
}
figcaption {
  margin-top: 0.3rem;
  color: var(--muted);
  font-size: 1.1rem;
  line-height: 1.25;
}
figcaption b {
  color: var(--ink);
}
figcaption span {
  display: block;
  color: var(--ink);
  font-size: 1.05rem;
}
.cell {
  fill: var(--outline);
  fill-opacity: 0.35;
  stroke: var(--accent);
  stroke-width: 3px;
}
.nucleus {
  fill: var(--ink);
  opacity: 0.6;
}
.grid {
  stroke: var(--outline);
  stroke-width: 1.2px;
}
.black {
  fill: var(--robot-edge);
  stroke: var(--outline);
}
.white {
  fill: #ffffff; /* encoding: white Go stones */
  stroke: var(--outline);
}
.helix {
  fill: none;
  stroke: var(--accent);
  stroke-width: 13px;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.helix.back {
  stroke: var(--outline);
}
.horse {
  color: var(--robot-metal);
}
.star {
  fill: var(--muted);
}
.helmet {
  fill: var(--ink);
  fill-opacity: 0.12;
  stroke: var(--ink);
  stroke-width: 2.5px;
}
</style>
