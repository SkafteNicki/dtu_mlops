<!-- A folder as it grows by itself, and the one from the course template (shortened). -->
<script setup lang="ts">
const MESS = ['main.py', 'main_new.py', 'main_new_WORKS.py', 'Untitled7.ipynb', 'model.pt', 'model_final.pt', 'DO_NOT_DELETE.zip']
const TREE = ['configs/', 'data/', 'models/', 'src/my_project/', '  data.py', '  model.py', '  train.py', 'tests/', 'pyproject.toml']
</script>

<template>
  <div class="tidy">
    <div><b>Before</b><pre>{{ MESS.join('\n') }}</pre></div>
    <div class="hl"><b>After</b><pre>{{ TREE.join('\n') }}</pre></div>
  </div>
</template>

<style scoped>
.tidy {
  display: grid;
  grid-template-columns: 1.15fr 1fr;
  gap: 1rem;
}
.tidy > div {
  padding: 0.7rem 0.9rem 0.8rem;
  border: 2px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.tidy > .hl {
  border-color: var(--accent);
}
b {
  font-size: 1.3rem;
}
.hl b {
  color: var(--accent);
}
pre {
  margin: 0.4rem 0 0;
  font-family: var(--font-mono);
  font-size: 1rem;
  line-height: 1.8;
}
</style>
