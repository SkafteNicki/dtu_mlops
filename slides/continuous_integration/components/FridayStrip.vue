<!-- Friday afternoon in a project repository. -->
<template>
  <div class="strip">
    <div class="panel">
      <div class="when">Friday 15:52</div>
      <Say>Tiny change. Straight to <code>main</code>!</Say>
      <Robot mood="smug" arms="point" :size="180" />
    </div>
    <div class="panel">
      <div class="when">Friday 15:53</div>
      <Say tail="right">Have a nice weekend!</Say>
      <Robot mood="happy" arms="up" flip :size="180" />
    </div>
    <div class="panel wide">
      <div class="when">Monday 09:00, the rest of the group</div>
      <code class="err">$ git pull && uv run train.py<br /><b>ImportError: cannot import name 'MyModel'</b></code>
      <div class="four">
        <Robot v-for="m in ['dead', 'worried', 'angry', 'sad']" :key="m" :mood="m" :arms="m === 'worried' ? 'shrug' : m === 'angry' ? 'hips' : 'down'" :size="112" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.strip {
  display: grid;
  grid-template-columns: 1fr 1fr 1.9fr;
  gap: 0.9rem;
}
.panel {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: space-between;
  height: 19rem;
  padding: 0.6rem 0.8rem 0.4rem;
  border: 3px solid var(--ink);
  border-radius: 6px;
  background: var(--surface);
  overflow: hidden;
}
.when {
  align-self: flex-start;
  color: var(--muted);
  font-size: 1.05rem;
  font-weight: 600;
}
.err {
  align-self: stretch;
  padding: 0.6rem 0.8rem !important;
  background: var(--paper) !important;
  font-size: 0.92rem !important;
  line-height: 1.6;
}
.err b {
  color: var(--accent);
}
.four {
  display: flex;
  justify-content: space-between;
  width: 100%;
}
</style>
