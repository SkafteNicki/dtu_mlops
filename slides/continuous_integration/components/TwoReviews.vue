<!-- The same reviewer, a small and a huge pull request. -->
<template>
  <div class="pair">
    <div class="panel">
      <div class="top"><b>Fix the crop</b><span><i class="plus">+7</i> <i class="minus">−3</i></span></div>
      <div class="scene">
        <Robot mood="angry" arms="point" :size="185" />
        <div class="notes">
          <span>Why 64 and not 224?</span><span>Can this be a function?</span><span>Typo in line 4</span><span>Missing test</span>
        </div>
      </div>
    </div>
    <div class="panel">
      <div class="top"><b>Project work</b><span><i class="plus">+4,218</i> <i class="minus">−782</i></span></div>
      <div class="scene">
        <Robot mood="happy" arms="up" :size="185" />
        <Say tail="none">Looks good to me!</Say>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pair {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1rem;
}
.panel {
  padding: 0.7rem 1rem 0.5rem;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
}
.top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-bottom: 0.5rem;
  border-bottom: 2px solid var(--outline);
  font-size: 1.35rem;
}
.top i {
  font-family: var(--font-mono);
  font-size: 1.15rem;
  font-style: normal;
  font-weight: 700;
}
.plus {
  color: #3fa35c; /* encoding: added lines in a diff */
}
.minus {
  color: var(--accent);
}
.scene {
  display: flex;
  gap: 1rem;
  align-items: center;
  height: 13rem;
}
.scene :deep(.say) {
  font-size: 1.5rem;
}
.notes {
  display: grid;
  gap: 0.45rem;
}
.notes span {
  padding: 0.25rem 0.7rem;
  border: 2px solid var(--outline);
  border-radius: 10px;
  background: var(--paper);
  font-size: 1.12rem;
}
</style>
