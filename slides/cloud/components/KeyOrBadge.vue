<!-- A service account as a robot: with a copyable front-door key (JSON key) or a visitor pass (Workload Identity Federation). -->
<template>
  <div class="two">
    <div class="side">
      <h3>JSON key</h3>
      <svg viewBox="0 0 366 230" role="img" aria-label="A worried robot holds a big key">
        <g transform="translate(14 14) scale(0.86)">
          <Robot bare mood="worried" arms="up" />
          <g class="key">
            <circle cx="180" cy="16" r="17" />
            <path d="M180,34 V90 M180,56 H200 M180,74 H196" />
          </g>
          <circle class="grip" cx="180" cy="99" r="9" />
        </g>
        <text x="200" y="78">a file</text>
        <text x="200" y="106">anyone can copy</text>
        <text x="200" y="134">works until you</text>
        <text x="200" y="162">delete it</text>
      </svg>
      <div class="tag">what we use this week</div>
    </div>
    <div class="side">
      <h3>Workload Identity Federation</h3>
      <svg viewBox="0 0 366 230" role="img" aria-label="A happy robot wears a visitor pass">
        <g transform="translate(14 14) scale(0.86)">
          <Robot bare mood="happy" arms="down" badge="PASS" />
          <path class="lanyard" d="M74,130 L88,150 M126,130 L112,150" />
        </g>
        <text x="200" y="78">a visitor pass</text>
        <text x="200" y="106">GitHub proves who</text>
        <text x="200" y="134">it is, Google hands</text>
        <text x="200" y="162">out a short token</text>
      </svg>
      <div class="tag solid">best practice, and week 3</div>
    </div>
  </div>
</template>

<style scoped>
.two {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.2rem;
}
.side {
  padding: 0.7rem 1.1rem 0.9rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
}
h3 {
  font-size: 1.35rem !important;
}
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 18.5px;
  font-weight: 500;
}
.key {
  fill: none;
  stroke: var(--ink);
  stroke-width: 9px;
}
.grip {
  fill: var(--robot-metal);
  stroke: var(--robot-edge);
  stroke-width: 3px;
}
.lanyard {
  fill: none;
  stroke: var(--ink);
  stroke-width: 4px;
}
</style>
