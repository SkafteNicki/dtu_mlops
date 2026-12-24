<!-- A cold start: the model was asleep, and the first visitor waits. -->
<template>
  <div class="strip">
    <div class="panel">
      <div class="time">03:11. All quiet</div>
      <div class="scene"><Robot mood="asleep" :size="172" /><div class="buzz"><mdi-cellphone-sound /></div></div>
    </div>
    <div class="panel">
      <div class="time">03:12. A stranger</div>
      <div class="scene"><Robot mood="worried" arms="shrug" :size="172" /><Say tail="none"><code>import torch</code><br />One moment…</Say></div>
    </div>
    <div class="panel">
      <div class="time"><slot name="late" /></div>
      <div class="scene"><Robot mood="happy" arms="up" :size="172" /><div><Say tail="none">Rock! Hello?</Say><div class="gone">The stranger left.</div></div></div>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: 0.78fr 1.15fr 1.07fr;
  gap: 0.8rem;
}
.panel {
  padding: 0.6rem 0.8rem 0.4rem;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
.time {
  font-size: 1.15rem;
  font-weight: 600;
}
.scene {
  display: flex;
  gap: 0.4rem;
  align-items: center;
  height: 12.6rem;
}
.scene code {
  white-space: nowrap;
  padding: 0;
  font-weight: 700;
}
.buzz {
  align-self: flex-end;
  margin-bottom: 1rem;
  color: var(--accent);
  font-size: 3.8rem;
  line-height: 1;
}
.gone {
  color: var(--muted);
  font-size: 1.1rem;
  line-height: 1.3;
}
</style>
