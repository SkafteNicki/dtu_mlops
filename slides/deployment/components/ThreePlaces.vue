<!-- Batch, online, edge: when the answer is made, and who travels. -->
<script setup lang="ts">
import rock from '../images/rock.jpg'
import paper from '../images/paper.jpg'
import scissors from '../images/scissors.jpg'
const hands = [rock, paper, scissors, paper, scissors, rock]
</script>

<template>
  <div class="cols">
    <div>
      <div class="name">Batch</div>
      <svg viewBox="0 0 270 190" role="img" aria-label="At night a pile of photos goes through the model and the answers are stored in a table">
        <defs>
          <marker id="places-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0,0 L10,5 L0,10 z" /></marker>
        </defs>
        <image v-for="(h, i) in hands" :key="i" :href="h" :x="(i % 2) * 40" :y="38 + Math.floor(i / 2) * 40" width="36" height="36" />
        <path class="go" d="M84,96 H102" marker-end="url(#places-arrow)" />
        <g transform="translate(100 38) scale(0.44)"><Robot bare mood="asleep" /></g>
        <path class="go" d="M190,96 H208" marker-end="url(#places-arrow)" />
        <g transform="translate(214 46)">
          <g v-for="i in 5" :key="i" :transform="`translate(0 ${(i - 1) * 21})`"><rect class="cell" width="54" height="17" rx="2" /><path class="ink" d="M8,8.5 H40" /></g>
        </g>
        <path class="moon" d="M150,2 a16,16 0 1 0 12,24 a13,13 0 0 1 -12,-24 z" />
      </svg>
      <div class="when"><b>Before</b> anyone asks</div>
      <div class="txt">A job on a schedule. The answers wait in a table.</div>
    </div>
    <div>
      <div class="name">Online</div>
      <svg viewBox="0 0 270 190" role="img" aria-label="A phone sends one photo to the model on a server, and one answer comes back">
        <rect class="phone" x="4" y="38" width="62" height="112" rx="10" />
        <image :href="rock" x="10" y="50" width="50" height="86" preserveAspectRatio="xMidYMid slice" />
        <path class="go" d="M76,76 H164" marker-end="url(#places-arrow)" />
        <path class="go hl" d="M164,112 H78" marker-end="url(#places-arrow)" />
        <text x="118" y="56">photo</text>
        <text class="hl" x="120" y="134">“rock”</text>
        <g transform="translate(168 32) scale(0.5)"><Robot bare mood="surprised" arms="up" /></g>
      </svg>
      <div class="when"><b>While</b> they wait</div>
      <div class="txt">The photo travels to the model. <b>That is today.</b></div>
    </div>
    <div>
      <div class="name">Edge</div>
      <svg viewBox="0 0 270 190" role="img" aria-label="The model sits inside the phone, no internet needed">
        <rect class="phone" x="78" y="2" width="114" height="184" rx="15" />
        <rect class="glass" x="86" y="16" width="98" height="154" rx="4" />
        <image :href="rock" x="86" y="16" width="98" height="62" preserveAspectRatio="xMidYMid slice" />
        <g transform="translate(97 80) scale(0.36)"><Robot bare mood="happy" /></g>
        <g class="nonet" transform="translate(228 60)"><path d="M-22,-6 a32,32 0 0 1 44,0 M-13,5 a18,18 0 0 1 26,0 M0,15 v0.5" /><path class="cross" d="M-22,20 L22,-20" /></g>
      </svg>
      <div class="when"><b>Without</b> the internet</div>
      <div class="txt">The model travels to the photo, and the photo stays on the phone.</div>
    </div>
  </div>
</template>

<style scoped>
.cols {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1.8rem;
}
.cols > div {
  padding-top: 0.5rem;
  border-top: 2px solid var(--ink);
}
.name {
  font-size: 1.9rem;
  font-weight: 700;
}
svg {
  display: block;
  width: 100%;
  margin: 0.4rem 0 0.9rem;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 22px;
  font-weight: 600;
  text-anchor: middle;
  dominant-baseline: central;
}
text.hl {
  fill: var(--accent);
}
.go {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
}
.go.hl {
  stroke: var(--accent);
}
.head {
  fill: var(--ink);
}
.cell {
  fill: var(--surface);
  stroke: var(--outline);
}
.ink {
  stroke: var(--accent);
  stroke-width: 4px;
}
.moon {
  fill: var(--muted);
}
.phone {
  fill: #35302e; /* encoding: a phone */
  stroke: var(--robot-metal);
  stroke-width: 3px;
}
.glass {
  fill: var(--paper);
}
.nonet path {
  fill: none;
  stroke: var(--muted);
  stroke-width: 6px;
  stroke-linecap: round;
}
.nonet .cross {
  stroke: var(--accent);
}
.when {
  font-size: 1.6rem;
}
.txt {
  margin-top: 0.3rem;
  color: var(--muted);
  font-size: 1.3rem;
  line-height: 1.35;
}
.when b {
  color: var(--accent);
}
</style>
