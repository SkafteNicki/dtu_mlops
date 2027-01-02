<!-- The hand from Day 1, before and after five labelled frames per class. Measured, issue 659 of the course repository: mean of five runs. -->
<template>
  <div class="payoff">
    <div class="side">
      <Robot mood="dead" :size="170" />
      <div class="num">33%</div>
      <div class="cap">on a real hand</div>
    </div>
    <div class="middle">
      <div class="photos">
        <span v-for="i in 5" :key="`p${i}`"><mdi-hand-front-right /></span>
        <span v-for="i in 5" :key="`r${i}`">
          <svg class="fist" viewBox="0 0 24 24" aria-hidden="true"><path d="M5,6 a2.2,2.2 0 0 1 4,0 a2.2,2.2 0 0 1 4,0 a2.2,2.2 0 0 1 4,0 a2,2 0 0 1 3.4,1.6 V15 a7,7 0 0 1 -14,2 L4,14 Z" /><path class="gap" d="M9,6 V12 M13,6 V12 M17,6 V12 M4.5,14 H13 a2,2 0 0 0 0,-3.2" /></svg>
        </span>
        <span v-for="i in 5" :key="`s${i}`"><mdi-hand-peace /></span>
      </div>
      <div class="cap">15 labelled photos</div>
      <svg viewBox="0 0 260 30" class="arrow" aria-hidden="true"><path d="M0,11 H226 V2 L258,15 L226,28 V19 H0 Z" /></svg>
    </div>
    <div class="side hot">
      <Robot mood="happy" arms="up" :size="170" />
      <div class="num">93%</div>
      <div class="cap">on the same hand</div>
    </div>
  </div>
</template>

<style scoped>
.payoff {
  display: grid;
  grid-template-columns: 1fr 1.1fr 1fr;
  gap: 24px;
  align-items: center;
}
.side {
  display: flex;
  flex-direction: column;
  align-items: center;
}
.num {
  margin-top: 6px;
  font-size: 5rem;
  font-weight: 700;
  line-height: 1;
}
.hot .num {
  color: var(--accent);
}
.cap {
  margin-top: 6px;
  color: var(--muted);
  font-size: 1.25rem;
}
.middle {
  display: flex;
  flex-direction: column;
  align-items: center;
}
.photos {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 8px;
}
.photos span {
  display: grid;
  width: 46px;
  height: 46px;
  border: 2px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  font-size: 1.7rem;
  place-items: center;
}
.fist {
  width: 1.7rem;
  fill: currentcolor;
}
.fist .gap {
  fill: none;
  stroke: var(--surface);
  stroke-width: 1.3px;
}
.arrow {
  width: 260px;
  margin-top: 14px;
}
.arrow path {
  fill: var(--accent);
}
</style>
