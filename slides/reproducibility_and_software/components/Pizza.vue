<!-- Dockerfile, image and container as recipe, frozen pizza and hot pizza. Clicks: 1 build, 2 run, 3 share. -->
<script setup lang="ts">
defineProps<{ step: number }>()
const DOTS = [[-22, -12], [10, -26], [24, 8], [-6, 20], [-30, 14]]
</script>

<template>
  <svg class="pizza" viewBox="0 0 877 392" role="img" aria-label="A Dockerfile is a recipe. docker build turns it into an image, a frozen pizza. docker run turns the image into containers, hot, as many as you like. docker push and pull go to a registry, the freezer in the supermarket.">
    <defs>
      <marker id="pz-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="tip" /></marker>
      <g id="pz-hot">
        <circle class="crust" r="50" /><circle class="sauce" r="42" /><circle class="cheese" r="38" />
        <circle v-for="(d, i) in DOTS" :key="i" class="pep" :cx="d[0]" :cy="d[1]" r="8.5" />
      </g>
    </defs>
    <!-- recipe -->
    <g>
      <text class="head" x="104" y="16">Dockerfile</text>
      <text class="sub" x="104" y="44">the recipe</text>
      <rect class="paper" x="14" y="66" width="180" height="174" rx="4" />
      <text v-for="(l, i) in ['FROM dough', 'COPY tomatoes', 'RUN add cheese', 'RUN freeze', 'ENTRYPOINT oven']" :key="l" class="code" x="28" :y="94 + i * 29">{{ l }}</text>
    </g>
    <!-- image -->
    <g class="fade" :class="{ hidden: step < 1 }">
      <path class="arrow" d="M206,153 H322" /><text class="cmd" x="262" y="130">docker build</text>
      <text class="head" x="430" y="16">Image</text>
      <text class="sub" x="430" y="44">the frozen pizza</text>
      <rect class="carton" x="338" y="66" width="184" height="174" rx="5" />
      <g transform="translate(430 142) scale(1.12)"><use href="#pz-hot" /></g>
      <text class="brand" x="430" y="222">train:latest</text>
      <g class="ice"><path v-for="[x, y] in [[356, 84], [504, 84], [504, 196]]" :key="x + y" :d="`M${x - 9},${y} h18 M${x - 4.5},${y - 8} l9,16 M${x + 4.5},${y - 8} l-9,16`" /></g>
    </g>
    <!-- containers -->
    <g class="fade" :class="{ hidden: step < 2 }">
      <path class="arrow" d="M534,153 H640" /><text class="cmd" x="585" y="130">docker run</text>
      <text class="head" x="760" y="16">Containers</text>
      <text class="sub" x="760" y="44">hot, as many as you like</text>
      <g v-for="[x, y] in [[706, 136], [822, 136], [764, 224]]" :key="x">
        <use href="#pz-hot" :x="x" :y="y" />
        <path class="steam" :d="`M${x - 14},${y - 40} q-7,-9 0,-17 t0,-15 M${x + 12},${y - 40} q-7,-9 0,-17 t0,-15`" />
      </g>
    </g>
    <!-- registry -->
    <g class="fade" :class="{ hidden: step < 3 }">
      <path class="arrow both" d="M430,250 V304" />
      <text class="cmd start" x="446" y="277">docker push / pull</text>
      <rect class="freezer" x="258" y="314" width="344" height="72" rx="6" />
      <text class="head" x="430" y="338">Registry</text>
      <text class="sub" x="430" y="366">the freezer in the supermarket</text>
    </g>
  </svg>
</template>

<style scoped>
.pizza { display: block; width: 100%; }
.fade { transition: opacity 0.4s; }
.hidden { opacity: 0; }
text { fill: var(--ink); font-family: var(--font-sans); font-size: 20px; text-anchor: middle; dominant-baseline: central; }
.head { font-size: 26px; font-weight: 700; }
.sub { fill: var(--muted); font-size: 19px; }
.cmd { fill: var(--ink); font-family: var(--font-mono); font-size: 15.5px; }
.start { text-anchor: start; }
.paper { fill: #f4efe6; stroke: var(--robot-edge); } /* encoding: paper */
.code { fill: #1a1718; font-family: var(--font-mono); font-size: 16px; text-anchor: start; } /* encoding: paper */
.arrow { fill: none; stroke: var(--ink); stroke-width: 3px; marker-end: url(#pz-arrow); }
.both { marker-start: url(#pz-arrow); }
.tip { fill: var(--ink); }
.carton { fill: #cfe3f0; stroke: var(--robot-edge); stroke-width: 2px; } /* encoding: freezer box */
.brand { fill: #1a1718; font-family: var(--font-mono); font-size: 18px; font-weight: 700; } /* encoding: freezer box */
.ice path { fill: none; stroke: #4d8bb3; stroke-width: 2.5px; } /* encoding: ice */
.crust { fill: #d59a4e; stroke: #7a4d1d; stroke-width: 2px; } /* encoding: pizza */
.sauce { fill: #c4402f; } /* encoding: pizza */
.cheese { fill: #f3cf6b; } /* encoding: pizza */
.pep { fill: #a92f2a; } /* encoding: pizza */
.steam { fill: none; stroke: var(--muted); stroke-width: 3px; stroke-linecap: round; }
.freezer { fill: var(--surface); stroke: var(--accent); stroke-width: 3px; }
</style>
