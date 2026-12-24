<!--
  Ordinary software against ML: what goes in, and which tests watch it.
  Redrawn after the course's unit testing module, which follows Breck et al. (2017).
-->
<template>
  <svg class="map" viewBox="0 0 877 400" role="img" aria-label="Ordinary software: code goes in, a program comes out, and a test watches the code. Machine learning: code and data go into training, a model comes out. Tests watch the code, the data, the training and the behaviour of the model.">
    <defs>
      <marker id="tm-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--muted)" /></marker>
    </defs>
    <text class="head" x="0" y="18">Ordinary software</text>
    <rect class="box" x="0" y="40" width="190" height="70" rx="6" /><text class="t" x="95" y="75">code</text>
    <path class="arrow" d="M196,75 H296" />
    <rect class="box" x="304" y="40" width="190" height="70" rx="6" /><text class="t" x="399" y="75">program</text>
    <rect class="test" x="20" y="98" width="150" height="34" rx="17" /><text class="tt" x="95" y="115">code tests</text>
    <text class="side" x="524" y="64">You wrote every rule.</text>
    <text class="side" x="524" y="92">Test the code, and you are nearly there.</text>

    <path class="rule" d="M0,160 H877" />
    <text class="head" x="0" y="186">Machine learning</text>
    <rect class="box" x="0" y="208" width="190" height="62" rx="6" /><text class="t" x="95" y="235">code</text>
    <rect class="box" x="0" y="312" width="190" height="62" rx="6" /><text class="t" x="95" y="339">data</text>
    <path class="arrow" d="M196,238 C250,238 252,274 298,281" /><path class="arrow" d="M196,344 C250,344 252,308 298,301" />
    <rect class="box" x="308" y="250" width="190" height="82" rx="6" /><text class="t" x="403" y="286">training</text>
    <path class="arrow" d="M504,291 H612" />
    <rect class="box" x="620" y="250" width="190" height="82" rx="6" /><text class="t" x="715" y="286">model</text>
    <text class="wrote" x="715" y="218">nobody wrote these rules</text>
    <g v-click="1">
      <rect class="test" x="20" y="256" width="150" height="34" rx="17" /><text class="tt" x="95" y="273">code tests</text>
      <rect class="test" x="20" y="360" width="150" height="34" rx="17" /><text class="tt" x="95" y="377">data tests</text>
      <rect class="test" x="318" y="318" width="170" height="34" rx="17" /><text class="tt" x="403" y="335">training tests</text>
      <rect class="test" x="620" y="318" width="190" height="34" rx="17" /><text class="tt" x="715" y="335">behaviour tests</text>
    </g>
  </svg>
</template>

<style scoped>
.map {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  dominant-baseline: central;
}
.head {
  font-size: 22px;
  font-weight: 700;
}
.t {
  font-size: 25px;
  font-weight: 600;
  text-anchor: middle;
}
.tt {
  fill: var(--on-accent);
  font-size: 19px;
  font-weight: 700;
  text-anchor: middle;
}
.side {
  font-size: 20px;
}
.wrote {
  fill: var(--muted);
  font-size: 20px;
  font-style: italic;
  text-anchor: middle;
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.test {
  fill: var(--accent);
}
.arrow {
  fill: none;
  stroke: var(--muted);
  stroke-width: 3px;
  marker-end: url(#tm-arrow);
}
.rule {
  stroke: var(--line);
  stroke-width: 2px;
}
</style>
