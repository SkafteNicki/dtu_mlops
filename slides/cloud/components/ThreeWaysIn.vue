<!-- Console, gcloud and code: three ways in, one API. -->
<template>
  <div role="img" aria-label="The console, the gcloud CLI and your own code all call the same Google Cloud APIs">
    <div class="ways">
      <div><mdi-cursor-default-click class="icon" /><b>Google Cloud Console</b><span>clicking, to find things</span></div>
      <div><mdi-console class="icon" /><b>gcloud CLI</b><span>typing, to repeat things</span></div>
      <div><mdi-language-python class="icon" /><b>Your code</b><span>to automate things</span></div>
    </div>
    <div class="arrows"><i>↓</i><i>↓</i><i>↓</i></div>
    <div class="api">the same Google Cloud APIs</div>
  </div>
</template>

<style scoped>
.ways,
.arrows {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1.1rem;
}
.ways > div {
  display: grid;
  grid-template-columns: 3.3rem 1fr;
  column-gap: 0.7rem;
  align-items: center;
  padding: 1.1rem 0.9rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.icon {
  grid-row: span 2;
  font-size: 3.3rem;
}
b {
  font-size: 1.3rem;
  line-height: 1.2;
}
span {
  color: var(--muted);
  font-size: 1.1rem;
}
.arrows i {
  font-size: 1.5rem;
  font-style: normal;
  line-height: 1.5;
  text-align: center;
}
.api {
  padding: 0.6rem;
  border-radius: 6px;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 1.3rem;
  font-weight: 600;
  text-align: center;
}
</style>
