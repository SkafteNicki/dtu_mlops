<!-- Technologies + processes + mindset = value. -->
<template>
  <div class="eq">
    <div><mdi-laptop /><b>Technologies</b><span>that support the lifecycle</span></div>
    <i>+</i>
    <div><mdi-sitemap-outline /><b>Processes</b><span>that keep everyone in sync</span></div>
    <i>+</i>
    <div><mdi-head-cog-outline /><b>Mindset</b><span>the whole lifecycle, not just your part</span></div>
    <i>=</i>
    <div class="hl"><mdi-hand-coin-outline /><b>Value</b><span>all the time</span></div>
  </div>
</template>

<style scoped>
.eq {
  display: grid;
  grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr;
  gap: 0.9rem;
  align-items: start;
}
.eq > div {
  display: flex;
  flex-direction: column;
  align-items: center;
  line-height: 1.25;
  text-align: center;
}
svg {
  width: 9rem;
  height: 9rem;
}
b {
  margin: 0.3rem 0 0.1rem;
  font-size: 1.6rem;
}
span {
  color: var(--muted);
  font-size: 1.2rem;
}
i {
  color: var(--muted);
  font-size: 3.2rem;
  font-style: normal;
  line-height: 9rem;
}
.hl svg,
.hl b {
  color: var(--accent);
}
</style>
