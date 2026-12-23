<!-- The course page's analogy: cooking for yourself at home, or running a restaurant. -->
<template>
  <div class="two">
    <div class="panel">
      <svg viewBox="0 0 420 262" role="img" aria-label="A robot fries an egg in its own kitchen">
        <path class="floor" d="M0,250 H420" />
        <rect class="unit" x="196" y="172" width="196" height="78" />
        <path class="lines" d="M294,172 V250 M206,186 h30 M306,186 h30" />
        <path class="pan" d="M218,164 h92 q-4,12 -18,12 h-56 q-14,0 -18,-12 z M218,166 h-40" />
        <path class="egg" d="M238,163 q-4,-12 14,-11 q8,-9 20,-1 q20,-2 16,12 z" /><circle class="yolk" cx="264" cy="156" r="7" />
        <path class="steam" d="M250,134 q-8,-12 0,-22 q8,-10 0,-22 M276,134 q-8,-12 0,-22 q8,-10 0,-22" />
        <g transform="translate(4 16) scale(0.95)"><Robot bare mood="happy" arms="point" /></g>
      </svg>
      <div class="cap"><b>Your notebook</b>dinner for one, once</div>
    </div>
    <div class="panel hl">
      <svg viewBox="0 0 420 262" role="img" aria-label="A chef robot in a restaurant with order tickets, plates and a queue of guests">
        <path class="floor" d="M0,250 H420" />
        <path class="rail" d="M12,22 H408" />
        <g v-for="(x, i) in [26, 80, 134, 188, 242, 296, 350]" :key="x" class="ticket"><rect :x="x" y="16" width="40" :height="i % 3 === 1 ? 52 : 42" /><path :d="`M${x + 8},30 h24 M${x + 8},40 h18`" /></g>
        <g transform="translate(6 76) scale(0.7)">
          <Robot bare mood="worried" arms="up" />
          <path class="hat" d="M58,40 V14 Q36,8 44,-10 Q56,-26 76,-18 Q100,-40 124,-18 Q146,-26 156,-10 Q164,8 142,14 V40 z" />
        </g>
        <rect class="unit" x="150" y="172" width="100" height="78" />
        <g v-for="x in [166, 200, 234]" :key="x" class="plate"><ellipse :cx="x" cy="166" rx="15" ry="5" /><path :d="`M${x - 10},163 q10,-18 20,0 z`" /></g>
        <mdi-account v-for="x in [262, 312, 362]" :key="x" :x="x" y="146" width="62" height="62" class="guest" />
        <mdi-account v-for="x in [286, 336]" :key="x" :x="x" y="196" width="62" height="62" class="guest" />
      </svg>
      <div class="cap"><b>MLOps</b>dinner for everyone, every night</div>
    </div>
  </div>
</template>

<style scoped>
.two {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.4rem;
}
.panel {
  border: 2px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.panel.hl {
  border-color: var(--accent);
}
.panel > svg {
  display: block;
  width: 100%;
  max-height: 218px;
  margin-top: 6px;
}
.cap {
  padding: 0.2rem 1rem 0.5rem;
  font-size: 1.25rem;
}
.cap b {
  margin-right: 0.6rem;
  font-size: 1.45rem;
}
.hl .cap b {
  color: var(--accent);
}
.floor,
.rail {
  stroke: var(--ink);
  stroke-width: 4px;
}
.unit {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
}
.lines,
.ticket path {
  fill: none;
  stroke: var(--outline);
  stroke-width: 3px;
}
.pan {
  fill: var(--ink);
  stroke: var(--ink);
  stroke-width: 6px;
  stroke-linecap: round;
}
.egg {
  fill: #ffffff; /* encoding: egg white */
}
.yolk {
  fill: #f4b52e; /* encoding: egg yolk */
}
.steam {
  fill: none;
  stroke: var(--muted);
  stroke-width: 4px;
  stroke-linecap: round;
}
.ticket rect {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 2px;
}
.hat {
  fill: #ffffff; /* encoding: chef's hat */
  stroke: var(--robot-edge);
  stroke-width: 4px;
}
.plate ellipse {
  fill: var(--ink);
}
.plate path {
  fill: var(--accent);
}
.guest {
  color: var(--ink);
}
</style>
