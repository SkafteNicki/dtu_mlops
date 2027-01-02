<!-- Cover: AlexNet was trained in a bedroom, on two gaming GPUs, for roughly 90 epochs. The parents have opinions. -->
<template>
  <svg
    class="scene"
    viewBox="0 0 520 480"
    role="img"
    aria-label="A robot with a mug sits up at night next to a computer with two glowing GPUs. A voice from the door says: go to bed. The robot says: can't, epoch 89 of 90."
  >
    <rect class="wall" x="8" y="66" width="504" height="406" rx="12" />
    <path class="floor" d="M8,424 H512" />
    <!-- window -->
    <g class="window">
      <rect x="34" y="96" width="92" height="96" rx="4" />
      <circle class="moon" cx="98" cy="126" r="15" />
      <circle class="bite" cx="91" cy="121" r="13" />
      <path d="M80,96 V192 M34,144 H126" />
      <circle v-for="[x, y] in [[50, 112], [62, 164], [46, 178], [104, 170]]" :key="x" class="star" :cx="x" :cy="y" r="2.2" />
    </g>
    <!-- the door, with light from the hallway -->
    <path class="light" d="M424,424 L340,472 H500 V424 z" />
    <rect class="hall" x="424" y="150" width="70" height="274" />
    <path class="door" d="M424,150 L400,138 V440 L424,424 z" />
    <circle class="knob" cx="408" cy="296" r="4.5" />
    <!-- the robot behind its desk -->
    <clipPath id="above-desk"><rect x="0" y="0" width="520" height="343" /></clipPath>
    <g clip-path="url(#above-desk)">
    <g transform="translate(140 164) scale(0.9)">
      <Robot bare mood="smug" arms="hold">
        <template #hold>
          <path class="handle" d="M18,-8 q16,2 0,20" />
          <rect class="mug" x="-19" y="-14" width="38" height="34" rx="4" />
          <path class="steam" d="M-7,-22 q-6,-7 0,-14 M7,-22 q-6,-7 0,-14" />
        </template>
      </Robot>
    </g>
    </g>
    <rect class="desk" x="26" y="342" width="352" height="15" rx="3" />
    <path class="leg" d="M44,357 V440 M360,357 V440" />
    <!-- monitor with the loss curve -->
    <path class="stand" d="M88,318 V340 M66,340 H110" />
    <rect class="screen" x="34" y="238" width="108" height="80" rx="5" />
    <path class="curve" d="M44,250 C54,296 74,302 132,306" />
    <!-- the computer: two GPUs behind the glass -->
    <rect class="case" x="302" y="214" width="70" height="127" rx="5" />
    <g v-for="y in [236, 286]" :key="y" class="gpu">
      <rect class="glow" x="306" :y="y - 5" width="62" height="42" rx="6" />
      <rect class="card" x="312" :y="y" width="50" height="32" rx="3" />
      <circle class="fan" cx="337" :cy="y + 16" r="11" />
      <path class="blade" :d="`M337,${y + 7} V${y + 25} M328,${y + 16} H346`" />
    </g>
    <!-- bubbles -->
    <g class="bubble">
      <path d="M320,8 h176 a12,12 0 0 1 12,12 v32 a12,12 0 0 1 -12,12 h-22 l-8,54 l-14,-54 h-132 a12,12 0 0 1 -12,-12 v-32 a12,12 0 0 1 12,-12 z" />
      <text x="408" y="37" class="shout">GO TO BED!</text>
    </g>
    <g class="bubble">
      <path d="M156,88 h206 a12,12 0 0 1 12,12 v30 a12,12 0 0 1 -12,12 h-104 l-12,15 l-10,-15 h-80 a12,12 0 0 1 -12,-12 v-30 a12,12 0 0 1 12,-12 z" />
      <text x="259" y="116">Can't. Epoch 89 of 90.</text>
    </g>
  </svg>
</template>

<style scoped>
.scene {
  display: block;
  width: 100%;
  max-height: 28rem;
}
.wall {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 3px;
}
.floor,
.leg,
.stand {
  fill: none;
  stroke: var(--outline);
  stroke-width: 4px;
}
.leg {
  stroke-width: 9px;
}
.window rect {
  fill: var(--robot-edge);
  stroke: var(--outline);
  stroke-width: 5px;
}
.window path {
  stroke: var(--outline);
  stroke-width: 4px;
}
.bite {
  fill: var(--robot-edge);
}
.moon,
.star {
  fill: #f1e3b0; /* encoding: moonlight */
}
.hall {
  fill: #f1d9a0; /* encoding: hallway light */
}
.light {
  fill: #f1d9a0; /* encoding: hallway light */
  opacity: 0.28;
}
.door {
  fill: var(--outline);
  stroke: var(--robot-edge);
  stroke-width: 2px;
}
.knob {
  fill: var(--paper);
}
.desk {
  fill: var(--outline);
  stroke: var(--robot-edge);
  stroke-width: 2px;
}
.screen,
.case {
  fill: var(--robot-edge);
  stroke: var(--outline);
  stroke-width: 4px;
}
.curve {
  fill: none;
  stroke: var(--accent);
  stroke-width: 4px;
  stroke-linecap: round;
}
.card {
  fill: var(--outline);
}
.fan {
  fill: var(--robot-edge);
}
.blade {
  stroke: var(--robot-metal);
  stroke-width: 3px;
}
.glow {
  fill: var(--accent);
  animation: glow 2.4s ease-in-out infinite;
}
@keyframes glow {
  50% {
    opacity: 0.55;
  }
}
.mug {
  fill: var(--ink);
  stroke: var(--robot-edge);
  stroke-width: 2px;
}
.handle,
.steam {
  fill: none;
  stroke: var(--ink);
  stroke-width: 4px;
  stroke-linecap: round;
}
.steam {
  stroke-width: 2.5px;
  opacity: 0.6;
}
.bubble path {
  fill: var(--paper);
  stroke: var(--ink);
  stroke-width: 3px;
  stroke-linejoin: round;
}
.bubble text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  font-weight: 500;
  text-anchor: middle;
  dominant-baseline: central;
}
.bubble .shout {
  fill: var(--accent);
  font-size: 25px;
  font-weight: 700;
}
</style>
