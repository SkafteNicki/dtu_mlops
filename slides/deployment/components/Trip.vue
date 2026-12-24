<!-- The trip of one photo, and the five questions of the lecture. -->
<script setup lang="ts">
import rock from '../images/rock.jpg'
const STOPS = [
  { q: 'How does a stranger ask?', a: 'an API', i: 1 },
  { q: 'Where does the model live?', a: 'cloud or phone', i: 2 },
  { q: 'How fast is the answer?', a: 'measure, then fix', i: 3 },
  { q: 'How do you replace it?', a: 'carefully', i: 4 },
  { q: 'What does it tell them?', a: 'more than a label', i: 5 },
]
</script>

<template>
  <div>
    <svg viewBox="0 0 877 206" role="img" aria-label="A photo travels from a phone to your model, and the answer rock travels back">
      <defs>
        <marker id="trip-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0,0 L10,5 L0,10 z" /></marker>
      </defs>
      <!-- the stranger -->
      <rect class="phone" x="40" y="8" width="104" height="188" rx="16" />
      <image :href="rock" x="49" y="26" width="86" height="148" preserveAspectRatio="xMidYMid slice" />
      <text class="who" x="170" y="176">a stranger</text>
      <!-- the trip -->
      <path class="go" d="M166,62 C330,14 470,14 634,62" marker-end="url(#trip-arrow)" />
      <path class="go back" d="M634,132 C470,180 330,180 166,132" marker-end="url(#trip-arrow)" />
      <text class="msg" x="400" y="54">one photo</text>
      <text class="msg hl" x="400" y="140">“rock”</text>
      <text class="mid" x="400" y="98">the internet</text>
      <!-- your model -->
      <g transform="translate(650 2) scale(0.78)"><Robot bare mood="surprised" arms="up" /></g>
      <text class="who r" x="812" y="176">you</text>
    </svg>
    <div class="qs">
      <div v-for="s in STOPS" :key="s.i">
        <b>{{ s.i }}</b>
        <div class="q">{{ s.q }}</div>
        <div class="a">{{ s.a }}</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
  dominant-baseline: central;
}
.phone {
  fill: #35302e; /* encoding: a phone */
  stroke: var(--robot-metal);
  stroke-width: 3px;
}
.go {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
}
.back {
  stroke: var(--accent);
}
.head {
  fill: var(--ink);
}
.msg {
  font-size: 26px;
  font-weight: 700;
  text-anchor: middle;
}
.hl {
  fill: var(--accent);
}
.mid {
  fill: var(--muted);
  text-anchor: middle;
}
.who {
  fill: var(--muted);
}
.qs {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 1.1rem;
  margin-top: 1.4rem;
}
.qs > div {
  padding-top: 0.7rem;
  border-top: 2px solid var(--ink);
}
.qs b {
  color: var(--accent);
  font-size: 2.2rem;
  line-height: 1;
}
.q {
  margin-top: 0.3rem;
  font-size: 1.25rem;
  font-weight: 600;
  line-height: 1.2;
}
.a {
  margin-top: 0.3rem;
  color: var(--muted);
  font-size: 1.1rem;
  line-height: 1.25;
}
</style>
