<!-- One HTTP request and its response, as sent to our API. -->
<script setup lang="ts">
import photo from '../images/rock.jpg'
</script>

<template>
  <div class="pair">
    <div class="card">
      <div class="who"><mdi-cellphone /> the stranger sends</div>
      <div class="row"><span>method</span><code><b>POST</b></code><small>here is something new</small></div>
      <div class="row"><span>URL</span><code>rps-….run.app<b>/predict</b></code><small>which of your functions</small></div>
      <div class="row"><span>body</span><img :src="photo" alt="A computer-generated hand making a rock" /><small>the photo, as bytes</small></div>
    </div>
    <div class="arrows" aria-hidden="true"><mdi-arrow-right-bold /><mdi-arrow-left-bold class="back" /></div>
    <div class="card hl">
      <div class="who"><mdi-robot-happy /> your API answers</div>
      <div class="row"><span>status</span><code><b>200</b> OK</code><small>it worked</small></div>
      <div class="row tall">
        <span>body</span>
        <pre>{"class": "rock",
 "confidence": 0.81}</pre>
        <small>JSON: a Python dict that every language can read</small>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pair {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 0.9rem;
  align-items: stretch;
}
.card {
  padding: 0.8rem 1.1rem;
  border: 2px solid var(--outline);
  border-radius: 8px;
  background: var(--surface);
}
.card.hl {
  border-color: var(--accent);
}
.who {
  display: flex;
  gap: 0.5rem;
  align-items: center;
  margin-bottom: 0.3rem;
  font-size: 1.35rem;
  font-weight: 700;
}
.row {
  display: grid;
  grid-template-columns: 4.2rem 1fr;
  gap: 0 0.6rem;
  align-items: center;
  padding: 0.5rem 0;
  border-top: 1px solid var(--line);
}
.row span {
  color: var(--muted);
  font-size: 1.1rem;
}
.row small {
  grid-column: 2;
  color: var(--muted);
  font-size: 1.05rem;
}
.row code,
pre {
  margin: 0;
  padding: 0 !important;
  background: none !important;
  font-family: var(--font-mono);
  font-size: 1.22rem !important;
  line-height: 1.5;
}
.row b {
  color: var(--accent);
}
img {
  width: 6rem;
  height: 5.6rem;
  border-radius: 4px;
  object-fit: cover;
}
.arrows {
  display: flex;
  flex-direction: column;
  gap: 1.2rem;
  justify-content: center;
  font-size: 2.6rem;
}
.back {
  color: var(--accent);
}
</style>
