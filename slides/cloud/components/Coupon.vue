<!-- The $50 teaching credit as a paper coupon. -->
<template>
  <svg class="coupon" viewBox="0 0 330 330" role="img" aria-label="A coupon: 50 dollars of Google Cloud credit, one per student, no refills">
    <g transform="rotate(-7 165 165)">
      <path class="paper" d="M14,74 H316 V140 a25,25 0 0 0 0,50 V256 H14 V190 a25,25 0 0 0 0,-50 z" />
      <path class="tear" d="M232,84 V246" />
      <text class="amount" x="128" y="186">$50</text>
      <text class="line" x="128" y="222">of Google Cloud</text>
      <text class="side" transform="translate(276 165) rotate(-90)">NO REFILLS</text>
    </g>
  </svg>
</template>

<style scoped>
.coupon {
  display: block;
  width: 100%;
}
.paper {
  fill: var(--accent);
}
.tear {
  stroke: var(--on-accent);
  stroke-width: 3px;
  stroke-dasharray: 7 7;
}
text {
  fill: var(--on-accent);
  font-family: var(--font-sans);
  text-anchor: middle;
}
.amount {
  font-size: 104px;
  font-weight: 700;
}
.line {
  font-size: 22px;
  font-weight: 600;
}
.side {
  font-size: 20px;
  font-weight: 700;
  letter-spacing: 1px;
  dominant-baseline: central;
}
</style>
