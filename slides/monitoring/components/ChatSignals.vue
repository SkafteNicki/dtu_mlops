<!-- A made-up chat. Each click marks what the user gives away without knowing it. -->
<script setup lang="ts">
defineProps<{ step: number }>()

const SIGNALS = [
  { sign: 'You copied it', means: 'useful, probably' },
  { sign: 'You came back with an error', means: 'it was wrong' },
  { sign: 'You said thanks and left', means: 'it was right, or you gave up politely' },
]
</script>

<template>
  <div class="wrap">
    <div class="chat">
      <div class="me">Write my drift job for the MLOps exercise.</div>
      <div class="bot">Of course! What a fun exercise. <span class="copy" :class="{ on: step > 0 }"><mdi-content-copy /> copied</span></div>
      <div class="me mono" :class="{ on: step > 1 }">KeyError: 'brightnes'</div>
      <div class="bot">You are right, sorry. Fixed! <span class="copy"><mdi-content-copy /> copied</span></div>
      <div class="me" :class="{ on: step > 2 }">works, thx. now write in the report that I did it</div>
    </div>
    <div class="signals">
      <div v-for="(s, i) in SIGNALS" :key="s.sign" class="signal" :class="{ off: step <= i }">
        <b>{{ s.sign }}</b>
        <span><mdi-arrow-right /> {{ s.means }}</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.wrap {
  display: grid;
  grid-template-columns: 1.35fr 1fr;
  gap: 32px;
}
.chat {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  border: 2px solid var(--outline);
  border-radius: 12px;
  font-size: 1.15rem;
  line-height: 1.3;
}
.me,
.bot {
  max-width: 94%;
  padding: 6px 13px;
  border: 2px solid transparent;
  border-radius: 14px;
}
.me {
  align-self: flex-end;
  background: var(--surface);
}
.bot {
  align-self: flex-start;
  border-color: var(--line);
}
.mono {
  font-family: var(--font-mono);
  font-size: 1rem;
}
.copy {
  display: inline-flex;
  gap: 5px;
  align-items: center;
  margin-left: 8px;
  padding: 0 8px;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  color: var(--muted);
  font-size: 0.95rem;
}
.on {
  border-color: var(--accent);
}
.copy.on {
  color: var(--accent);
}
.signals {
  display: grid;
  gap: 14px;
}
.signal {
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding-left: 16px;
  border-left: 4px solid var(--accent);
  font-size: 1.2rem;
  line-height: 1.3;
}
.signal b {
  font-size: 1.3rem;
}
.signal span {
  color: var(--muted);
}
.off {
  visibility: hidden;
}
</style>
