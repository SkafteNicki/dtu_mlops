<!-- Cover: detective robot at an evidence board, looking for whoever trained the 95% model. The suspect is itself. -->
<template>
  <svg class="cover-scene" viewBox="0 0 520 470" role="img" aria-label="A robot detective with a magnifying glass studies an evidence board. The clues are a 95 percent result, a missing seed and an unknown PyTorch version. The suspect is the robot itself.">
    <rect class="board" x="60" y="8" width="452" height="368" rx="6" />
    <!-- 95% -->
    <g transform="translate(86 32) rotate(-3)">
      <rect class="note" width="126" height="84" />
      <text class="huge" x="63" y="40">95%</text>
      <text class="hand" x="63" y="69">best model ever</text>
    </g>
    <!-- seed -->
    <g transform="translate(378 28) rotate(4)">
      <rect class="note" width="112" height="66" />
      <text class="mono" x="56" y="24">seed =</text>
      <text class="huge hot" x="56" y="47">???</text>
    </g>
    <!-- version -->
    <g transform="translate(376 200) rotate(-3)">
      <rect class="note" width="124" height="66" />
      <text class="mono" x="62" y="27">torch 2.</text>
      <text class="hand" x="62" y="49">something?</text>
    </g>
    <!-- files -->
    <g transform="translate(330 292) rotate(2)">
      <rect class="note" width="118" height="72" />
      <text class="mono small" x="59" y="18">train.py</text>
      <text class="mono small" x="59" y="37">train2.py</text>
      <text class="mono small" x="59" y="56">train_OK.py</text>
    </g>
    <g class="string">
      <path d="M152,34 L295,78 L432,34" />
      <path d="M295,78 L386,298" />
      <path d="M295,78 L438,203" />
    </g>
    <!-- the suspect -->
    <g transform="translate(236 74)">
      <rect class="note" width="118" height="152" />
      <rect class="photo" x="9" y="9" width="100" height="106" />
      <svg x="9" y="9" width="100" height="106" viewBox="0 0 100 106"><g transform="translate(-4 8) scale(0.54)"><Robot bare mood="worried" arms="down" /></g></svg>
      <text class="hand strong" x="59" y="127">SUSPECT</text>
      <text class="hand" x="59" y="142">me, last month</text>
    </g>
    <g class="pin"><circle v-for="[x, y] in [[152, 34], [295, 78], [432, 34], [386, 298], [438, 203]]" :key="x" :cx="x" :cy="y" r="6.5" /></g>
    <!-- the detective -->
    <g transform="translate(20 176) scale(1.13)">
      <Robot bare mood="surprised" arms="point" />
      <path class="brim" d="M22,50 Q30,34 52,34 H148 Q170,34 178,50 Q140,40 100,40 Q60,40 22,50 Z" />
      <path class="hat" d="M52,36 Q54,-6 100,-8 Q146,-6 148,36 Q100,28 52,36 Z" />
      <path class="check" d="M76,-2 Q72,14 74,31 M100,-8 V30 M124,-2 Q128,14 126,31 M56,14 Q100,4 144,14" />
      <circle class="bow" cx="100" cy="-10" r="6" />
      <path class="handle" d="M196,134 L212,112" />
      <circle class="lens" cx="225" cy="92" r="25" />
    </g>
  </svg>
</template>

<style scoped>
.cover-scene { display: block; width: 100%; max-height: 27.5rem; }
.board { fill: var(--surface); stroke: var(--outline); stroke-width: 7px; }
.note { fill: #f4efe6; stroke: var(--robot-edge); stroke-width: 1.5px; } /* encoding: paper */
.photo { fill: #b9d3e6; } /* encoding: photo background */
text { fill: #1a1718; font-family: var(--font-sans); text-anchor: middle; dominant-baseline: central; } /* encoding: ink on paper */
.huge { font-size: 38px; font-weight: 700; }
.hot { fill: #b3202a; } /* encoding: red on paper */
.hand { font-size: 16px; font-weight: 500; }
.strong { font-weight: 700; }
.mono { font-family: var(--font-mono); font-size: 17px; }
.small { font-size: 15.5px; }
.string path { fill: none; stroke: var(--accent); stroke-width: 3px; }
.pin circle { fill: var(--accent); stroke: var(--robot-edge); stroke-width: 2px; }
.hat, .brim { fill: #a58a62; stroke: var(--robot-edge); stroke-width: 3px; stroke-linejoin: round; } /* encoding: tweed */
.check { fill: none; stroke: #7a6340; stroke-width: 2.5px; } /* encoding: tweed */
.bow { fill: #7a6340; stroke: var(--robot-edge); stroke-width: 2.5px; } /* encoding: tweed */
.lens { fill: rgba(190, 220, 240, 0.28); stroke: var(--ink); stroke-width: 6px; }
.handle { stroke: var(--ink); stroke-width: 9px; stroke-linecap: round; }
</style>
