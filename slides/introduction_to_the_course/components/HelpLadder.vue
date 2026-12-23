<!-- Who to ask, in order. Rooms, TA hours and the stream come from ../logistics.ts. -->
<script setup lang="ts">
import { logistics } from '../logistics'
</script>

<template>
  <div class="ladder">
    <div class="step" style="margin-left: 0"><b>1</b><mdi-account-multiple /><div><h3>Your neighbour</h3>You have already met. Explaining it is how you find the bug.</div></div>
    <div class="step" style="margin-left: 3.2rem"><b>2</b><mdi-slack /><div><h3>Slack</h3><code>#s1</code> for today, <code>#s2</code> tomorrow, and so on. Read <code>#general</code> every day.</div></div>
    <div class="step" style="margin-left: 6.4rem"><b>3</b><mdi-hand-wave /><div><h3>A teaching assistant</h3>{{ logistics.taHours || 'We help all day on exercise days.' }} Students on campus go first.</div></div>
    <div class="step" style="margin-left: 9.6rem"><b>4</b><mdi-account-tie-voice /><div><h3>Nicki</h3>For everything else: your group, your exam, your ideas for the course.</div></div>
  </div>
</template>

<style scoped>
.step {
  display: flex;
  gap: 1rem;
  align-items: center;
  width: 43rem;
  margin-bottom: 0.65rem;
  padding: 0.55rem 1.1rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  font-size: 1.12rem;
  line-height: 1.3;
}
.step > b {
  color: var(--accent);
  font-size: 2.2rem;
  line-height: 1;
}
.step > svg {
  flex: none;
  width: 2.1rem;
  height: 2.1rem;
}
.step h3 {
  margin: 0;
  font-size: 1.35rem;
}
</style>
