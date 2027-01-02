<!-- What an image holds and what stays outside. -->
<template>
  <svg class="limits" viewBox="0 0 877 262" role="img" aria-label="Inside the image: your code, Python, 52 packages and a small Linux. Outside: data, secrets, the CPU, the GPU and its driver.">
    <path class="lid" d="M20,38 L56,8 H394 L430,38 Z" />
    <rect class="box" x="20" y="38" width="410" height="216" rx="4" />
    <text class="head inv" x="225" y="24">in the image</text>
    <g v-for="([t, y]) in [['your code and configs', 64], ['Python and all packages', 128], ['a small Linux', 192]]" :key="t">
      <rect class="in" x="40" :y="y - 6" width="370" height="52" rx="4" /><text class="mid" x="225" :y="+y + 20">{{ t }}</text>
    </g>
    <text class="head" x="672" y="24">not in the image</text>
    <g v-for="([a, b, y]) in [['the data', 'mount it: docker run -v', 58], ['secrets', 'hand them over at run time', 124], ['the CPU and the GPU', 'seed 42: 90.6% on one, 76.1% on the other', 190]]" :key="a">
      <rect class="out" x="478" :y="y" width="399" height="56" rx="4" />
      <text class="b" x="494" :y="+y + 19">{{ a }}</text><text class="s" x="494" :y="+y + 41">{{ b }}</text>
    </g>
  </svg>
</template>

<style scoped>
.limits { display: block; width: 100%; }
text { fill: var(--ink); font-family: var(--font-sans); font-size: 21px; dominant-baseline: central; }
.head { font-size: 24px; font-weight: 700; text-anchor: middle; }
.inv { fill: var(--on-accent); font-size: 20px; }
.lid, .box { fill: var(--accent); stroke: var(--robot-edge); stroke-width: 2px; }
.in { fill: var(--paper); }
.mid { text-anchor: middle; font-weight: 600; }
.out { fill: none; stroke: var(--outline); stroke-width: 2px; stroke-dasharray: 7 5; }
.b { font-weight: 700; }
.s { fill: var(--muted); font-size: 19px; }
</style>
