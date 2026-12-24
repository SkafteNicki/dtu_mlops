<!-- OpenAI, April 2025: three reviews of a new chatbot model. -->
<template>
  <div class="wrap">
    <div class="cards">
      <div class="card"><mdi-check-bold class="ok" /><div><b>Offline tests</b>“generally looked good”</div></div>
      <div class="card"><mdi-check-bold class="ok" /><div><b>A/B test</b>users “liked it”</div></div>
      <div class="card hl"><mdi-help class="hm" /><div><b>A few expert testers</b>it “felt” slightly off</div></div>
    </div>
    <div class="right">
      <div class="bot"><Robot mood="love" :size="150" /><Say>What a brilliant question! You are so right!</Say></div>
      <div class="out">April 2025: they shipped. It told people what they wanted to hear. <b>The rollback started three days later.</b></div>
    </div>
  </div>
</template>

<style scoped>
.wrap {
  display: grid;
  grid-template-columns: 1fr 1.05fr;
  gap: 2rem;
  align-items: center;
  height: 19.6rem;
}
.cards {
  display: grid;
  gap: 1rem;
}
.card {
  display: flex;
  gap: 1.1rem;
  align-items: center;
  padding: 0.9rem 1.2rem;
  border: 2px solid var(--outline);
  border-radius: 8px;
  background: var(--surface);
  font-size: 1.3rem;
  line-height: 1.35;
}
.card.hl {
  border-color: var(--accent);
}
.card b {
  display: block;
  font-size: 1.5rem;
}
.ok,
.hm {
  flex: none;
  font-size: 2.6rem;
}
.hm {
  color: var(--accent);
}
.bot {
  display: flex;
  gap: 0.8rem;
  align-items: center;
}
.bot :deep(.say) {
  font-size: 1.4rem;
}
.out {
  margin-top: 1rem;
  font-size: 1.45rem;
  line-height: 1.35;
}
</style>
