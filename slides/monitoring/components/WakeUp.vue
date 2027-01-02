<!-- Would you get out of bed for this? One verdict per click. The alarms are made up. -->
<script setup lang="ts">
defineProps<{ step: number }>()

const ALARMS = [
  { text: '6% of requests fail, for 5 minutes', get: 'up', why: 'People feel it now' },
  { text: 'CPU at 92%', get: 'sleep', why: 'Answers still fast? Let it work' },
  { text: 'Brightness drift: KS 0.51', get: 'sleep', why: 'Look at it after coffee' },
  { text: '0 requests in the last hour', get: 'up', why: 'No errors. Also no users' },
  { text: 'The last 400 answers: all “scissors”', get: 'depends', why: 'A game can wait. A hospital cannot' },
]
const WORD: Record<string, string> = { up: 'Get up', sleep: 'Sleep', depends: 'Depends' }
</script>

<template>
  <div class="alarms">
    <div v-for="(a, i) in ALARMS" :key="a.text" class="alarm">
      <div class="pager"><span class="clock">03:0{{ i + 1 }}</span>{{ a.text }}</div>
      <div class="verdict" :class="[a.get, { off: step <= i }]">
        <mdi-run-fast v-if="a.get === 'up'" /><mdi-bed v-else-if="a.get === 'sleep'" /><mdi-help-circle-outline v-else />
        <div><b>{{ WORD[a.get] }}</b><span>{{ a.why }}</span></div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.alarms {
  display: grid;
  gap: 9px;
}
.alarm {
  display: grid;
  grid-template-columns: 1.3fr 1fr;
  gap: 24px;
  align-items: center;
  height: 60px;
}
.pager {
  display: flex;
  gap: 16px;
  align-items: center;
  height: 100%;
  padding: 0 18px;
  border: 2px solid var(--outline);
  border-radius: 10px;
  background: var(--surface);
  font-size: 1.3rem;
  font-weight: 600;
}
.clock {
  color: var(--muted);
  font-family: var(--font-mono);
  font-size: 1.05rem;
  font-weight: 400;
}
.verdict {
  display: flex;
  gap: 14px;
  align-items: center;
  font-size: 1.1rem;
  line-height: 1.25;
}
.verdict svg {
  flex: none;
  font-size: 2.1rem;
}
.verdict b {
  display: block;
  font-size: 1.25rem;
}
.verdict span {
  color: var(--muted);
}
.up svg,
.up b {
  color: var(--accent);
}
.off {
  visibility: hidden;
}
</style>
