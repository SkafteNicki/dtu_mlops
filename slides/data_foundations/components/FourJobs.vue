<!-- The map of the day: the pipeline from image to model, and which module builds which part. -->
<template>
  <svg viewBox="0 0 877 378" role="img" aria-label="Images go into bronze, bronze becomes silver, silver becomes gold, gold trains the model. Labels go into bronze. Checks sit between the layers. The pipeline runs all of it.">
    <defs>
      <marker id="fj-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <!-- 4: the pipeline around it all -->
    <rect class="frame" x="178" y="116" width="532" height="148" rx="10" />
    <path class="hint" d="M668,268 V312" />
    <text class="t left" x="626" y="336">Pipelines</text>
    <text class="sub left" x="626" y="362">one command runs it all</text>
    <!-- layers -->
    <g v-for="(l, i) in ['Bronze', 'Silver', 'Gold']" :key="l" :transform="`translate(${206 + i * 176} 150)`">
      <rect class="box" width="124" height="82" rx="6" />
      <text class="name" x="62" y="26">{{ l }}</text>
      <text class="sub" x="62" y="53">{{ ['as it arrived', 'checked', 'ready to train'][i] }}</text>
    </g>
    <g class="box end">
      <rect x="0" y="150" width="130" height="82" rx="6" />
      <rect x="752" y="150" width="125" height="82" rx="6" />
    </g>
    <text class="name" x="65" y="191">Images</text>
    <text class="name" x="814" y="191">Model</text>
    <path class="arrow" d="M684,191 H746" marker-end="url(#fj-a)" />
    <path class="arrow" d="M132,191 H200" marker-end="url(#fj-a)" />
    <path class="arrow" d="M332,191 H376" marker-end="url(#fj-a)" />
    <path class="arrow" d="M508,191 H552" marker-end="url(#fj-a)" />
    <!-- 3: gates -->
    <path class="gate" d="M354,138 V244 M530,138 V244" />
    <path class="hint" d="M354,268 V298 M530,268 V298 M354,298 H530 M442,298 V312" />
    <text class="t left" x="400" y="336">Validation</text>
    <!-- 2: labels -->
    <path class="arrow" d="M268,312 V238" marker-end="url(#fj-a)" />
    <text class="t left" x="218" y="336">Labeling</text>
    <text class="sub left" x="218" y="362">says who?</text>
    <text class="sub left" x="400" y="362">stop bad data</text>
    <!-- 1: layers -->
    <path class="hint" d="M268,144 V72 M444,144 V72 M620,144 V72 M268,72 H620 M444,72 V50" />
    <text class="t" x="444" y="26">Data layers and versioning</text>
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
  font-size: 18px;
  text-anchor: middle;
  dominant-baseline: central;
}
.box,
.end rect {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.name {
  font-size: 23px;
  font-weight: 700;
}
.sub {
  fill: var(--muted);
}
.frame {
  fill: none;
  stroke: var(--accent);
  stroke-width: 2.5px;
  stroke-dasharray: 9 6;
}
.arrow {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2.5px;
}
marker path {
  fill: var(--ink);
}
.gate {
  stroke: var(--accent);
  stroke-width: 6px;
}
.hint {
  fill: none;
  stroke: var(--muted);
  stroke-width: 1.5px;
}
.t {
  font-size: 22px;
  font-weight: 600;
}
.left {
  text-anchor: start;
}
</style>
