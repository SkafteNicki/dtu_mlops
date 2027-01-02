<!-- Data is a function of bronze and code: keep those two, rebuild the rest. -->
<template>
  <svg viewBox="0 0 877 214" role="img" aria-label="Bronze plus code gives silver and gold. Keep bronze and code, everything else can be rebuilt.">
    <g class="keep">
      <rect x="2" y="2" width="220" height="138" rx="8" />
      <rect x="282" y="2" width="220" height="138" rx="8" />
    </g>
    <rect class="out" x="586" y="2" width="289" height="138" rx="8" />
    <text class="big" x="112" y="50">Bronze</text>
    <text class="sub" x="112" y="84">images and labels,</text>
    <text class="sub" x="112" y="108">never edited</text>
    <text class="big" x="392" y="50">Code</text>
    <text class="mono" x="392" y="86">git commit</text>
    <text class="mono" x="392" y="110">+ uv.lock</text>
    <text class="big out-t" x="730" y="50">Silver, gold</text>
    <text class="sub" x="730" y="84">same input, same bytes,</text>
    <text class="sub" x="730" y="108">every time</text>
    <text class="op" x="252" y="70">+</text>
    <text class="op" x="544" y="70">=</text>
    <path class="brace" d="M2,152 V164 H502 V152" />
    <text class="verdict red" x="252" y="192">keep these two forever</text>
    <path class="brace" d="M586,152 V164 H875 V152" />
    <text class="verdict" x="730" y="192">delete it, build it again</text>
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
  text-anchor: middle;
  dominant-baseline: central;
}
rect {
  fill: var(--surface);
  stroke-width: 2.5px;
}
.keep rect {
  stroke: var(--accent);
}
.out {
  stroke: var(--outline);
  stroke-dasharray: 9 6;
}
.big {
  font-size: 31px;
  font-weight: 700;
}
.sub {
  fill: var(--muted);
  font-size: 20px;
}
.mono {
  fill: var(--muted);
  font-family: var(--font-mono);
  font-size: 18px;
}
.op {
  font-size: 46px;
  font-weight: 700;
}
.brace {
  fill: none;
  stroke: var(--muted);
  stroke-width: 2px;
}
.verdict {
  font-size: 23px;
  font-weight: 600;
}
.red {
  fill: var(--accent);
}
</style>
