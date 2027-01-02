<!-- An exercise day and a project day on one clock, 9 to 17. Widths follow the hours; the lunch break is not fixed. -->
<script setup lang="ts">
const X0 = 20
const W = 104
const at = (h: number) => X0 + (h - 9) * W
</script>

<template>
  <svg class="day" viewBox="0 0 875 324" role="img" aria-label="Exercise days start with a lecture at 9, then exercises until 14 to 17. Project days are project work with an office hour.">
    <defs>
      <linearGradient id="day-fade" x1="0" x2="1"><stop class="s0" offset="0.6" /><stop class="s1" offset="1" /></linearGradient>
    </defs>
    <g v-for="h in 9" :key="h"><text class="hour" :x="at(h + 8)" y="16">{{ h + 8 }}</text><path class="tick" :d="`M${at(h + 8)},26 V314`" /></g>

    <text class="title" x="24" y="52">Exercise day</text>
    <rect class="lecture" :x="at(9)" y="74" :width="W * 0.75" height="80" />
    <text class="on" :x="at(9) + 39" y="114">lecture</text>
    <rect class="work" :x="at(9.75) + 4" y="74" :width="at(14) - at(9.75) - 4" height="80" />
    <rect class="fade" :x="at(14)" y="74" :width="at(17) - at(14)" height="80" />
    <text class="lab" :x="at(12.1)" y="101">exercises, alone or in small groups</text>
    <text class="sub" :x="at(12.1)" y="128">remember to take a lunch break</text>
    <text class="lab" :x="at(15.4)" y="101">done at 14, or at 17</text>
    <text class="sub" :x="at(15.4)" y="128">it depends on you</text>

    <text class="title" x="24" y="198">Project day</text>
    <rect class="maybe" :x="at(9)" y="220" :width="W * 0.75" height="80" />
    <text class="sub" :x="at(9) + 39" y="248">maybe</text>
    <text class="sub" :x="at(9) + 39" y="270">a talk</text>
    <rect class="project" :x="at(9.75) + 4" y="220" :width="at(17) - at(9.75) - 4" height="80" />
    <text class="inv" :x="at(13.4)" y="248">your group decides where, when and how</text>
    <text class="inv small" :x="at(13.4)" y="275">we keep office hours for project questions</text>
  </svg>
</template>

<style scoped>
.day {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.hour {
  fill: var(--muted);
  font-size: 17px;
}
.tick {
  stroke: var(--line);
  stroke-dasharray: 2 6;
  stroke-width: 1.5px;
}
.title {
  font-size: 22px;
  font-weight: 600;
  text-anchor: start;
}
.lab,
.inv {
  font-size: 21px;
  font-weight: 600;
}
.sub {
  fill: var(--muted);
  font-size: 18px;
}
.lecture {
  fill: var(--accent);
}
.on {
  fill: var(--on-accent);
  font-size: 20px;
  font-weight: 600;
}
.work {
  fill: var(--surface);
}
.fade {
  fill: url(#day-fade);
}
.s0 {
  stop-color: var(--surface);
}
.s1 {
  stop-color: var(--surface);
  stop-opacity: 0;
}
.maybe {
  fill: none;
  stroke: var(--outline);
  stroke-width: 2px;
  stroke-dasharray: 6 5;
}
.project {
  fill: var(--ink);
}
.inv {
  fill: var(--paper);
}
.inv.small {
  font-size: 18px;
  font-weight: 400;
}
</style>
