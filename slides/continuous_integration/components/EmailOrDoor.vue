<!-- A warning nobody has to act on, against a merge button that is locked. -->
<script setup lang="ts">
defineProps<{ fixed: boolean }>()
</script>

<template>
  <div class="two">
    <div>
      <h2>Knight Capital, 08:01 to 09:30</h2>
      <div class="inbox">
        <div class="bar"><mdi-email-outline /> Inbox <b>97 unread</b></div>
        <div v-for="n in 4" :key="n" class="mail"><i /> Power Peg disabled <span>automatic</span></div>
        <div class="more">… and 93 more</div>
      </div>
    </div>
    <div>
      <h2>Your repository, from today</h2>
      <div class="merge">
        <div class="row"><mdi-close-circle v-if="!fixed" class="bad" /><mdi-check-circle v-else class="ok" /><div><b>{{ fixed ? 'All checks have passed' : '1 of 3 checks failed' }}</b><span>Run tests <em>Required</em></span></div></div>
        <div class="row"><mdi-close-circle v-if="!fixed" class="bad" /><mdi-check-circle v-else class="ok" /><div><b>{{ fixed ? 'Approved' : 'Review required' }}</b><span>One teammate has to say yes</span></div></div>
        <div class="row"><mdi-check-circle class="ok" /><div><b>All comments are answered</b></div></div>
        <div class="button" :class="{ open: fixed }"><mdi-lock v-if="!fixed" /><mdi-source-merge v-else /> {{ fixed ? 'Merge pull request' : 'Merging is blocked' }}</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.two {
  display: grid;
  grid-template-columns: 1fr 1.1fr;
  gap: 2rem;
}
h2 {
  margin: 0 0 0.6rem !important;
  font-size: 1.35rem !important;
}
.inbox,
.merge {
  height: 18rem;
  border: 2px solid var(--outline);
  border-radius: 8px;
  background: var(--surface);
  overflow: hidden;
}
.bar {
  display: flex;
  gap: 0.6rem;
  align-items: center;
  padding: 0.7rem 1rem;
  border-bottom: 2px solid var(--outline);
  font-size: 1.3rem;
}
.bar b {
  margin-left: auto;
  color: var(--accent);
}
.mail {
  display: flex;
  gap: 0.7rem;
  align-items: center;
  padding: 0.58rem 1rem;
  border-bottom: 1px solid var(--line);
  font-size: 1.2rem;
  font-weight: 600;
}
.mail i {
  width: 0.6rem;
  height: 0.6rem;
  border-radius: 50%;
  background: var(--accent);
}
.mail span {
  margin-left: auto;
  color: var(--muted);
  font-size: 1rem;
  font-weight: 400;
}
.more {
  padding: 0.5rem 1rem;
  color: var(--muted);
  font-size: 1.15rem;
}
.merge {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 0.9rem 1.1rem;
}
.row {
  display: flex;
  gap: 0.9rem;
  align-items: center;
  font-size: 1.25rem;
  line-height: 1.3;
}
.row svg {
  flex: none;
  width: 2.1rem;
  height: 2.1rem;
}
.row span {
  display: block;
  color: var(--muted);
  font-size: 1.05rem;
}
.row em {
  margin-left: 0.4rem;
  padding: 0 0.5rem;
  border: 1px solid var(--outline);
  border-radius: 99px;
  font-style: normal;
}
.bad {
  color: var(--accent);
}
.ok {
  color: #3fa35c; /* encoding: a passed check on GitHub */
}
.button {
  display: flex;
  gap: 0.6rem;
  align-items: center;
  justify-content: center;
  padding: 0.6rem;
  border: 2px solid var(--accent);
  border-radius: 6px;
  color: var(--accent);
  font-size: 1.4rem;
  font-weight: 700;
}
.button.open {
  border-color: #2a7f43; /* encoding: GitHub's merge button */
  background: #2a7f43; /* encoding: GitHub's merge button */
  color: #ffffff; /* encoding: GitHub's merge button */
}
</style>
