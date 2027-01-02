<!-- The autoresearch loop: change one file, train five minutes, keep or throw away. The robot does the night shift. -->
<template>
  <svg class="night" viewBox="0 0 877 300" role="img" aria-label="The robot at night: change train.py, train for 5 minutes, better? Keep it, otherwise throw it away, and again.">
    <defs>
      <marker id="nt-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <g transform="translate(0 40)">
      <circle class="moon" cx="26" cy="6" r="22" /><circle class="cut" cx="37" cy="0" r="19" />
      <g transform="translate(26 26) scale(0.92)">
        <Robot bare mood="happy" arms="hold"><template #hold>
          <path class="mug" d="M-17,-16 H17 V16 H-17 Z M17,-8 h9 v14 h-9" />
          <path class="steam" d="M-7,-24 q-6,-8 0,-16 M7,-24 q-6,-8 0,-16" />
        </template></Robot>
      </g>
    </g>
    <g transform="translate(254 0)">
      <g v-for="(s, i) in [['Change', 'one file'], ['Train', '5 minutes'], ['Measure', 'one number']]" :key="i" :transform="`translate(${i * 214} 30)`">
        <rect class="box" width="176" height="104" rx="8" />
        <text class="t" x="88" y="38">{{ s[0] }}</text><text class="s" x="88" y="72">{{ s[1] }}</text>
        <path v-if="i < 2" class="arr" d="M180,52 H208" marker-end="url(#nt-a)" />
      </g>
      <path class="arr" d="M516,138 V206 H92 V144" marker-end="url(#nt-a)" />
      <text class="t hl" x="304" y="184">better? keep it</text>
      <text class="s" x="304" y="232">worse? throw it away. About 100 rounds before breakfast</text>
    </g>
  </svg>
</template>

<style scoped>
.night {
  display: block;
  width: 96%;
}
.moon {
  fill: #e8d9a0; /* encoding: the moon */
}
.cut {
  fill: var(--paper);
}
.mug {
  fill: #ffffff; /* encoding: a mug */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.steam {
  fill: none;
  stroke: var(--outline);
  stroke-width: 3px;
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2.5px;
}
.arr {
  fill: none;
  stroke: var(--accent);
  stroke-width: 5px;
}
marker path {
  fill: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.t {
  font-size: 29px;
  font-weight: 700;
}
.hl {
  fill: var(--accent);
}
.s {
  font-size: 22px;
}
</style>
