<!-- A failed check stops the pipeline; a person adds a rule with a reason and runs it again. -->
<template>
  <svg viewBox="0 0 877 232" role="img" aria-label="Bronze goes into build silver and then the check, which fails. Nothing is saved. A person reads the error, adds a rule to silver_rules.csv and reruns.">
    <defs>
      <marker id="sl-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="ink" d="M0,0 L10,5 L0,10 z" /></marker>
      <marker id="sl-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="red" d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <rect class="box" x="2" y="10" width="146" height="70" rx="6" />
    <text class="name" x="75" y="35">bronze</text>
    <text class="sub" x="75" y="60">untouched</text>
    <path class="arrow" d="M150,45 H196" marker-end="url(#sl-a)" />
    <rect class="box" x="202" y="10" width="146" height="70" rx="6" />
    <text class="name" x="275" y="45">build silver</text>
    <path class="arrow" d="M350,45 H396" marker-end="url(#sl-a)" />
    <rect class="stop" x="402" y="10" width="146" height="70" rx="6" />
    <text class="name on" x="475" y="35">check</text>
    <text class="sub on" x="475" y="60">FAILED</text>
    <g class="dim">
      <path class="arrow dash" d="M550,45 H596" marker-end="url(#sl-a)" />
      <rect class="box dash" x="602" y="10" width="120" height="70" rx="6" />
      <text class="name" x="662" y="45">gold</text>
      <path class="arrow dash" d="M724,45 H750" />
      <rect class="box dash" x="755" y="10" width="120" height="70" rx="6" />
      <text class="name" x="815" y="45">W&amp;B</text>
      <text class="sub" x="738" y="104">nothing saved, nothing logged</text>
    </g>
    <!-- the human loop -->
    <path class="back" d="M475,84 V166 H436" marker-end="url(#sl-r)" />
    <text class="lab" x="488" y="140">somebody reads the error…</text>
    <rect class="rule" x="118" y="140" width="314" height="54" rx="6" />
    <text class="mono" x="275" y="168">silver_rules.csv</text>
    <text class="lab mid" x="275" y="214">…and adds a rule, with a reason</text>
    <path class="back" d="M275,136 V88" marker-end="url(#sl-r)" />
    <text class="lab" x="288" y="112">run again</text>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.stop {
  fill: var(--accent);
}
.name {
  font-size: 22px;
  font-weight: 700;
}
.sub {
  fill: var(--muted);
  font-size: 18px;
}
.on {
  fill: var(--on-accent);
}
.arrow {
  stroke: var(--ink);
  stroke-width: 2.5px;
}
.dash {
  stroke-dasharray: 7 6;
}
.dim {
  opacity: 0.75;
}
.back {
  fill: none;
  stroke: var(--accent);
  stroke-width: 3px;
}
.rule {
  fill: var(--surface);
  stroke: var(--accent);
  stroke-width: 2.5px;
}
.mono {
  font-family: var(--font-mono);
  font-size: 22px;
  font-weight: 700;
}
.lab {
  font-size: 20px;
  text-anchor: start;
}
.mid {
  text-anchor: middle;
}
.ink {
  fill: var(--ink);
}
.red {
  fill: var(--accent);
}
</style>
