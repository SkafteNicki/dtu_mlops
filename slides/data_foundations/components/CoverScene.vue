<!-- Cover: the model goes fishing in the data lake. It catches a boot, and the label says fish. -->
<template>
  <svg class="cover-scene" viewBox="0 0 520 480" role="img" aria-label="A robot in a rowing boat on the data lake has caught an old boot. The tag on the boot says label: fish. The robot is proud.">
    <!-- the sign on the shore -->
    <path class="post" d="M462,204 V352" />
    <g transform="rotate(4 462 170)">
      <rect class="board" x="404" y="136" width="116" height="66" rx="5" />
      <text class="sign" x="462" y="159">DATA</text>
      <text class="sign" x="462" y="183">LAKE</text>
    </g>
    <!-- rod and line -->
    <path class="line" d="M352,96 V196" />
    <!-- the catch -->
    <g transform="translate(300 192)">
      <path class="boot" d="M26,4 H78 V62 Q80,74 98,78 Q128,84 128,104 V112 H26 Z" />
      <path class="sole" d="M22,112 H132 V124 H70 V120 H52 V124 H22 Z" />
      <path class="lace" d="M60,20 H78 M58,34 H78 M58,48 H79" />
      <path class="drop" d="M40,136 v10 M78,134 v14 M112,136 v8" />
    </g>
    <path class="line" d="M330,262 L300,276" />
    <g transform="rotate(-7 246 286)">
      <rect class="tagcard" x="188" y="266" width="118" height="38" rx="5" />
      <text class="mono" x="247" y="286">label: fish</text>
    </g>
    <!-- the fisher -->
    <g transform="translate(46 116) scale(0.94)"><Robot bare mood="happy" arms="hold"><template #hold><path class="rod" d="M-34,34 Q140,-60 225,-197" /></template></Robot></g>
    <!-- boat -->
    <path class="boat" d="M20,316 H284 Q268,372 232,376 H76 Q36,372 20,316 Z" />
    <path class="plank" d="M30,336 H276" />
    <!-- lake -->
    <path class="water" d="M0,356 q20,-12 40,0 t40,0 t40,0 t40,0 t40,0 t40,0 t40,0 t40,0 t40,0 t40,0 t40,0 t40,0 t40,0 V470 H0 Z" />
    <g class="junk">
      <g transform="translate(30 402) rotate(-5)"><rect width="156" height="34" rx="4" /><text x="78" y="18">data_final.csv</text></g>
      <g transform="translate(212 424) rotate(4)"><rect width="140" height="34" rx="4" /><text x="70" y="18">Copy of Copy</text></g>
      <g transform="translate(380 396) rotate(-3)"><rect width="118" height="34" rx="4" /><text x="59" y="18">IMG_(1)(1)</text></g>
    </g>
    <!-- speech -->
    <g class="bubble">
      <path d="M30,14 H236 Q252,14 252,30 V66 Q252,82 236,82 H172 L150,110 L146,82 H30 Q14,82 14,66 V30 Q14,14 30,14 Z" />
      <text x="133" y="49">More training data!</text>
    </g>
  </svg>
</template>

<style scoped>
.cover-scene {
  display: block;
  width: 100%;
  max-height: 29rem;
  overflow: visible;
}
text {
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.post {
  stroke: #8a5a33; /* encoding: wood */
  stroke-width: 12px;
}
.board {
  fill: #a9713f; /* encoding: wood */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.sign {
  fill: #ffffff; /* encoding: paint on wood */
  font-size: 24px;
  font-weight: 700;
}
.rod {
  fill: none;
  stroke: #a9713f; /* encoding: wood */
  stroke-width: 7px;
  stroke-linecap: round;
}
.line {
  stroke: var(--ink);
  stroke-width: 2px;
}
.boot {
  fill: #6d5a4e; /* encoding: old leather */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.sole {
  fill: #35302e; /* encoding: rubber */
}
.lace {
  stroke: #e5e0df; /* encoding: shoelaces */
  stroke-width: 4px;
}
.drop {
  stroke: #6fa8d6; /* encoding: water */
  stroke-width: 4px;
  stroke-linecap: round;
}
.tagcard {
  fill: var(--accent);
}
.mono {
  fill: var(--on-accent);
  font-family: var(--font-mono);
  font-size: 16px;
  font-weight: 700;
}
.boat {
  fill: #a9713f; /* encoding: wood */
  stroke: var(--robot-edge);
  stroke-width: 4px;
}
.plank {
  stroke: #7d5230; /* encoding: wood */
  stroke-width: 4px;
}
.water {
  fill: #28587f; /* encoding: water */
}
.junk rect {
  fill: #1c405e; /* encoding: files under water */
}
.junk text {
  fill: #b9d3e8; /* encoding: files under water */
  font-family: var(--font-mono);
  font-size: 16.5px;
}
.bubble path {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.bubble text {
  fill: var(--ink);
  font-size: 23px;
  font-weight: 600;
}
</style>
