<!-- src: pages/projects.md on dev, "Day 1", "Exam" and "Hand-in of coding agent traces". -->
<template>
  <div class="due">
    <svg viewBox="0 0 875 74" role="img" aria-label="Timeline from 4 to 22 January with hand-ins on 8 and 22 January">
      <path class="axis" d="M10,30 H865" />
      <g v-for="d in 19" :key="d"><path class="tick" :d="`M${12 + (d - 1) * 47},24 v12`" /></g>
      <text x="12" y="62" class="start">today</text>
      <circle cx="200" cy="30" r="13" /><text x="200" y="62" class="b">Friday 8 January</text>
      <circle cx="858" cy="30" r="13" /><text x="866" y="62" class="b end">Friday 22 January, midnight</text>
    </svg>
    <div class="cards">
      <div class="card">
        <h4>Your group · 8 January</h4>
        <h2><mdi-link-variant /> The repository</h2>
        <p>Hand in the link on DTU Learn.</p>
        <p>With a project description in the <code>README</code>: at least 300 words.</p>
      </div>
      <div class="card">
        <h4>Your group · 22 January</h4>
        <h2><mdi-file-document-edit-outline /> The report</h2>
        <p>31 questions in <code>reports/README.md</code>, on the main branch.</p>
        <p>A script collects it at midnight. It does not read Slack messages about 00:03.</p>
      </div>
      <div class="card">
        <h4>Each of you · 22 January</h4>
        <h2><mdi-robot-outline /> Agent traces</h2>
        <p>Did you use a coding agent in the course? Upload the zip file on DTU Learn.</p>
        <p>We give you the script that makes it.</p>
      </div>
    </div>
  </div>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
  margin-bottom: 0.7rem;
}
.cards svg {
  display: inline-block;
  width: 1.1em;
  margin: 0 0.15rem 0 0;
  vertical-align: -0.12em;
}
.axis {
  stroke: var(--ink);
  stroke-width: 3px;
}
.tick {
  stroke: var(--outline);
  stroke-width: 2px;
}
circle {
  fill: var(--accent);
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 19px;
  text-anchor: middle;
}
.b {
  fill: var(--ink);
  font-weight: 600;
}
.start {
  text-anchor: start;
}
.end {
  text-anchor: end;
}
.cards {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
}
.card {
  min-height: 16.4rem;
  font-size: 1.22rem;
  padding: 0.9rem 1.1rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.card h2 {
  margin: 0.2rem 0 0.6rem;
}
.card p {
  line-height: 1.35;
}
</style>
