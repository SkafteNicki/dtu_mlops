<!-- An IAM policy read as one sentence, on the running example. -->
<script setup lang="ts">
const PARTS = [
  { q: 'Who?', a: 'your project group', sub: 'user, group or service account', icon: 'who' },
  { q: 'Can do what?', a: 'read objects', sub: 'a role: Storage Object Viewer', icon: 'role' },
  { q: 'On which resource?', a: 'the photo bucket', sub: 'bucket, VM or whole project', icon: 'what' },
  { q: 'Under which conditions?', a: 'Monday to Friday', sub: 'optional', icon: 'when' },
]
</script>

<template>
  <div class="iam">
    <div v-for="p in PARTS" :key="p.q" class="part">
      <div class="q">{{ p.q }}</div>
      <div class="glyph">
        <mdi-account-group v-if="p.icon === 'who'" />
        <mdi-eye v-else-if="p.icon === 'role'" />
        <mdi-pail v-else-if="p.icon === 'what'" />
        <mdi-calendar-week v-else />
      </div>
      <div class="a">{{ p.a }}</div>
      <div class="sub">{{ p.sub }}</div>
    </div>
  </div>
</template>

<style scoped>
.iam {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.8rem;
}
.part {
  padding: 1.2rem 0.6rem 1.2rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  text-align: center;
}
.q {
  color: var(--accent);
  min-height: 3.4rem;
  font-size: 1.3rem;
  line-height: 1.25;
  font-weight: 600;
}
.glyph {
  display: flex;
  justify-content: center;
  margin: 0.5rem 0 0.7rem;
  font-size: 6rem;
}
.a {
  font-size: 1.55rem;
  font-weight: 700;
  line-height: 1.2;
}
.sub {
  margin-top: 0.35rem;
  color: var(--muted);
  font-size: 1.15rem;
  line-height: 1.3;
}
</style>
