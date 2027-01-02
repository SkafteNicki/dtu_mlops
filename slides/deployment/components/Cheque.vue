<!-- A giant prize cheque, drawn. -->
<template>
  <svg viewBox="0 0 400 200" role="img" aria-label="A giant cheque: one million dollars to the best model. For: 10 percent better ratings.">
    <g transform="rotate(-4 200 100)">
      <rect class="paper" x="12" y="18" width="376" height="164" rx="6" />
      <rect class="edge" x="22" y="28" width="356" height="144" rx="3" />
      <text class="s" x="38" y="50">Pay to</text>
      <text class="m" x="38" y="76">the best model</text>
      <text class="big" x="38" y="116">$1,000,000</text>
      <text class="s" x="38" y="154">for: 10% better ratings</text>
      <text class="date" x="362" y="50">2009</text>
      <path class="sign" d="M274,152 q14,-26 20,-4 q6,12 14,-8 q6,-12 12,4 q8,10 18,-6 q8,-8 30,2" />
    </g>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
.paper {
  fill: #efe9dc; /* encoding: a paper cheque */
  stroke: var(--robot-edge);
  stroke-width: 2px;
}
.edge {
  fill: none;
  stroke: var(--robot);
  stroke-width: 2px;
}
text {
  fill: #1d1a1b; /* encoding: ink on paper */
  font-family: var(--font-sans);
  font-size: 18px;
  dominant-baseline: central;
}
.m {
  font-size: 25px;
  font-weight: 600;
}
.big {
  fill: #b3202a; /* encoding: ink on paper */
  font-size: 46px;
  font-weight: 700;
}
.date {
  text-anchor: end;
}
.sign {
  fill: none;
  stroke: #28587f; /* encoding: a signature in blue ink */
  stroke-width: 3px;
}
</style>
