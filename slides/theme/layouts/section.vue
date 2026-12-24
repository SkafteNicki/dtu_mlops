<!-- Section break: a big title with an accent bar, no section number. -->
<template>
  <div class="slidev-layout section"><slot /></div>
</template>

<style scoped>
.section {
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.section :deep(h1) {
  max-width: 85%;
  margin: 0 0 0.6rem;
  padding-left: 1.4rem;
  border-left: 5px solid var(--accent);
  font-size: 3.4rem;
}
.section :deep(p) {
  padding-left: 1.7rem;
  color: var(--muted);
  font-size: 1.35rem;
}
</style>
