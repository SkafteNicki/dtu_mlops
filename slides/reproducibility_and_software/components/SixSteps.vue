<!-- The six steps, with the day each one is taught. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const S = [
  { what: 'Use version control', how: 'git commit', day: 'Tuesday', done: true },
  { what: 'Use templates', how: 'cookiecutter', day: 'Tuesday', done: true },
  { what: 'Write down your dependencies', how: 'uv.lock', day: 'Monday', done: true },
  { what: 'Document your code', how: 'README.md', day: 'every day', done: false },
  { what: 'Test your code', how: 'pytest', day: 'next Monday', done: false },
  { what: 'Containerize your code', how: 'docker build', day: 'today', done: false },
]
</script>

<template>
  <div class="six">
    <div v-for="(s, i) in S" :key="s.what" class="step" :class="{ off: step < i + 1, now: s.day === 'today' }">
      <div class="icon">
        <logos-git-icon v-if="i === 0" /><logos-python v-else-if="i === 2" /><logos-docker-icon v-else-if="i === 5" />
        <mdi-cookie v-else-if="i === 1" class="mono" /><mdi-file-document-outline v-else-if="i === 3" class="mono" /><mdi-test-tube v-else class="mono" />
      </div>
      <div class="what">{{ i + 1 }}. {{ s.what }}</div>
      <code>{{ s.how }}</code>
      <div class="day">{{ s.done ? '✓ ' : '' }}{{ s.day }}</div>
    </div>
  </div>
</template>

<style scoped>
.six { display: grid; }
.step { display: grid; grid-template-columns: 3.4rem 1fr 12rem 9rem; gap: 1rem; align-items: center; height: 4rem; border-top: 1px solid var(--line); font-size: 1.55rem; transition: opacity 0.3s; }
.off { opacity: 0; }
.icon { display: grid; font-size: 2rem; place-items: center; }
.mono { color: var(--muted); }
.what { font-weight: 600; }
.day { color: var(--muted); font-size: 1.2rem; text-align: right; }
.now { border-color: var(--accent); }
.now .day, .now .what { color: var(--accent); font-weight: 700; }
</style>
