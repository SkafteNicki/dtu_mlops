<!-- A $7 budget and a $72,000 bill on one linear scale. The budget is 0.08 px wide, so it is marked, not drawn. -->
<template>
  <svg class="bill" viewBox="0 0 880 236" role="img" aria-label="On one scale, the 72,000 dollar bill fills the slide and the 7 dollar budget is invisible">
    <text class="name" x="0" y="28">the budget: $7</text>
    <path class="mark" d="M1,42 V78" />
    <text class="note" x="14" y="68">drawn to scale</text>
    <text class="name" x="0" y="132">the bill: $72,000</text>
    <rect x="0" y="148" width="880" height="84" />
  </svg>
</template>

<style scoped>
.bill {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
}
.name {
  font-size: 31px;
  font-weight: 700;
}
.note {
  fill: var(--muted);
  font-size: 21px;
}
rect {
  fill: var(--accent);
}
.mark {
  stroke: var(--accent);
  stroke-width: 1px;
}
</style>
