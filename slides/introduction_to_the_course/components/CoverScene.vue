<!-- Cover: first day of school. The model's backpack holds every tool of the course. -->
<template>
  <svg class="cover-scene" viewBox="0 0 520 480" role="img" aria-label="A small robot carries an enormous backpack stuffed with tools. It says: I work! On my laptop.">
    <!-- things sticking out of the bag -->
    <g class="stick">
      <path d="M196,130 L180,40 M392,130 L418,48" />
    </g>
    <g class="card" transform="rotate(-10 180 60)"><rect x="140" y="18" width="80" height="80" rx="12" /><logos-git-icon x="156" y="34" width="48" height="48" /></g>
    <g class="card" transform="rotate(6 268 40)"><rect x="224" y="2" width="92" height="92" rx="12" /><logos-docker-icon x="236" y="20" width="68" height="56" /></g>
    <g class="card" transform="rotate(12 372 70)"><rect x="330" y="22" width="84" height="84" rx="12" /><logos-pytorch-icon x="349" y="38" width="46" height="52" /></g>
    <!-- the bag -->
    <path class="bag" d="M150,140 Q150,84 210,84 H380 Q440,84 440,140 V400 Q440,436 404,436 H186 Q150,436 150,400 Z" />
    <path class="flap" d="M144,126 Q148,80 210,80 H380 Q442,80 446,126 V176 Q446,200 420,200 H170 Q144,200 144,176 Z" />
    <g class="card patch">
      <g transform="rotate(-6 206 140)"><rect x="174" y="110" width="62" height="62" rx="10" /><logos-python x="186" y="122" width="38" height="38" /></g>
      <g transform="rotate(4 296 138)"><rect x="262" y="106" width="68" height="64" rx="10" /><logos-google-cloud x="274" y="120" width="44" height="36" /></g>
      <g transform="rotate(-4 388 142)"><rect x="354" y="110" width="66" height="62" rx="10" /><logos-prometheus x="368" y="122" width="38" height="38" /></g>
    </g>
    <!-- side pocket with the name tag -->
    <g class="tagline" transform="rotate(7 455 250)">
      <path d="M440,206 Q462,206 462,232" />
      <rect x="388" y="230" width="142" height="64" rx="6" />
      <text x="460" y="252">property of</text>
      <text class="mono" x="459" y="278">model_v2_final</text>
    </g>
    <!-- the owner -->
    <g transform="translate(192 208) scale(1.04)">
      <Robot bare mood="happy" arms="hips" />
      <path class="strap" d="M66,134 V190 M134,134 V190" />
    </g>
    <!-- speech -->
    <g class="bubble">
      <path d="M22,232 H168 Q184,232 184,248 V256 L214,276 L184,284 V294 Q184,310 168,310 H22 Q6,310 6,294 V248 Q6,232 22,232 Z" />
      <text x="95" y="264">I work!</text>
      <text x="95" y="292">On my laptop.</text>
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
.stick path {
  stroke: var(--outline);
  stroke-width: 8px;
}
.card rect {
  fill: #ffffff; /* encoding: tool logos need a white card in both colour schemes */
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.bag {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 4px;
}
.flap {
  fill: var(--line);
  stroke: var(--ink);
  stroke-width: 4px;
}
.strap {
  fill: none;
  stroke: var(--ink);
  stroke-width: 11px;
}
.tagline path {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
}
.tagline rect {
  fill: var(--ink);
}
.tagline text {
  fill: var(--paper);
  font-family: var(--font-sans);
  font-size: 17px;
  text-anchor: middle;
}
.tagline .mono {
  font-family: var(--font-mono);
  font-size: 16px;
  font-weight: 700;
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
  font-size: 23px;
  font-weight: 600;
  text-anchor: middle;
}
</style>
