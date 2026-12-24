<!-- 4.5 million patients with diabetes / 200 retina specialists = 22,500 each. One dot is 100 patients. -->
<template>
  <div class="one">
    <div class="doc"><mdi-doctor /><b>1</b> retina specialist</div>
    <div>
      <svg viewBox="0 0 640 262" role="img" aria-label="225 dots, one for every 100 patients: 22,500 patients per specialist">
        <circle v-for="n in 225" :key="n" :cx="12 + ((n - 1) % 25) * 25.6" :cy="12 + Math.floor((n - 1) / 25) * 29.5" r="10.5" />
      </svg>
      <div class="cap"><b>22,500</b> patients with diabetes. One dot is 100 people.</div>
    </div>
  </div>
</template>

<style scoped>
.one {
  display: grid;
  grid-template-columns: 12rem 1fr;
  gap: 2rem;
  align-items: center;
}
.doc {
  font-size: 1.35rem;
  text-align: center;
}
.doc svg {
  display: block;
  width: 11.5rem;
  height: 11.5rem;
  margin: 0 auto;
  color: var(--accent);
}
.doc b,
.cap b {
  font-size: 1.8rem;
}
.cap {
  margin-top: 0.3rem;
  font-size: 1.35rem;
}
circle {
  fill: var(--outline);
}
</style>
