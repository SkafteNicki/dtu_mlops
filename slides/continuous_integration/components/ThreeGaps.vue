<!-- What Knight lacked, and the three steps of today. -->
<template>
  <div class="gaps">
    <div class="gap">
      <div class="had">One technician copied it. <b>Nobody looked.</b></div>
      <logos-git-icon class="logo" />
      <h2>1. Pull requests</h2>
      <p>Small changes, and a second pair of eyes on each</p>
    </div>
    <div class="gap">
      <div class="had">A change in 2005. <b>Nobody tested it.</b></div>
      <simple-icons-pytest class="logo pt" />
      <h2>2. Tests</h2>
      <p>Write down what must be true, as code</p>
    </div>
    <div class="gap">
      <div class="had">97 warnings by e-mail. <b>Nobody had to act.</b></div>
      <logos-github-actions class="logo" />
      <h2>3. Automation</h2>
      <p>A machine runs the tests on every change, and can say no</p>
    </div>
  </div>
</template>

<style scoped>
.gaps {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1.4rem;
}
.gap {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
}
.had {
  position: relative;
  display: grid;
  align-content: center;
  width: 100%;
  min-height: 6.6rem;
  margin-bottom: 2.2rem;
  padding: 0.7rem 0.9rem;
  border: 2px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
  font-size: 1.4rem;
  line-height: 1.35;
}
.had b {
  color: var(--accent);
}
.had::after {
  position: absolute;
  bottom: -1.5rem;
  left: calc(50% - 0.8rem);
  border: solid transparent;
  border-width: 0.9rem 0.8rem 0;
  border-top-color: var(--accent);
  content: '';
}
.logo {
  width: 6.2rem;
  height: 6.2rem;
}
.pt {
  color: #0a9edc; /* encoding: pytest brand blue */
}
h2 {
  margin: 0.8rem 0 0.2rem !important;
  font-size: 1.9rem !important;
}
p {
  margin: 0 !important;
  font-size: 1.35rem;
  line-height: 1.35;
}
</style>
