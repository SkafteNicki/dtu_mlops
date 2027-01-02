<!-- 1,000 identical requests to a language model at temperature 0, He et al. 2025. -->
<template>
  <svg class="answers" viewBox="0 0 877 206" role="img" aria-label="A thousand answers are identical for 102 tokens. Then 992 say Queens, New York and 8 say New York City. In the end there are 80 different answers.">
    <text class="b" x="0" y="66">1,000 ×</text>
    <text class="mono" x="0" y="100">“Feynman was born</text>
    <text class="mono" x="0" y="126">on May 11, 1918, in…</text>
    <path class="trunk" d="M250,98 H372" />
    <text class="s" x="311" y="76">102 tokens</text>
    <path class="most" d="M372,98 C420,98 420,56 468,56" />
    <path class="few" d="M372,98 C420,98 420,150 468,150" />
    <text class="mono" x="480" y="42">Queens, New York…</text><text class="s start" x="480" y="70">992 times</text>
    <text class="mono hot" x="480" y="138">New York City…</text><text class="s start" x="480" y="166">8 times</text>
    <text class="huge" x="800" y="80">80</text>
    <text class="mid" x="800" y="132">different answers</text>
    <text class="mid" x="800" y="156">in the end</text>
  </svg>
</template>

<style scoped>
.answers { display: block; width: 100%; }
text { fill: var(--ink); font-family: var(--font-sans); font-size: 19px; dominant-baseline: central; }
.b { font-size: 30px; font-weight: 700; }
.mono { font-family: var(--font-mono); font-size: 18px; }
.s { fill: var(--muted); font-size: 18px; text-anchor: middle; }
.start { text-anchor: start; }
.mid { text-anchor: middle; }
.hot { fill: var(--accent); }
.huge { fill: var(--accent); font-size: 84px; font-weight: 700; text-anchor: middle; }
path { fill: none; stroke: var(--outline); stroke-width: 12px; }
.most { stroke-width: 11px; }
.few { stroke: var(--accent); stroke-width: 3px; }
</style>
