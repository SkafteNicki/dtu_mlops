<!-- Training loss of the course baseline with and without optimizer.zero_grad(), 10 epochs, smoothed over 25 steps. -->
<script setup lang="ts">
const OK = [1.106, 1.103, 1.101, 1.102, 1.102, 1.099, 1.098, 1.095, 1.093, 1.085, 1.072, 1.044, 1.029, 1.013, 0.977, 0.946, 0.91, 0.856, 0.824, 0.801, 0.753, 0.712, 0.719, 0.711, 0.706, 0.718, 0.674, 0.61, 0.572, 0.572, 0.55, 0.538, 0.523, 0.499, 0.513, 0.493, 0.461, 0.524, 0.531, 0.487, 0.472, 0.463, 0.43, 0.355, 0.337, 0.36, 0.347, 0.32, 0.311, 0.341, 0.356, 0.304, 0.259, 0.279, 0.297, 0.277, 0.267, 0.273, 0.272, 0.271, 0.253, 0.238, 0.287] // prettier-ignore
const BAD = [1.108, 1.103, 1.101, 1.107, 1.108, 1.101, 1.098, 1.099, 1.099, 1.099, 1.099, 1.099, 1.099, 1.097, 1.099, 1.105, 1.106, 1.105, 1.109, 1.107, 1.11, 1.106, 1.102, 1.1, 1.101, 1.101, 1.104, 1.108, 1.105, 1.106, 1.103, 1.097, 1.099, 1.099, 1.098, 1.099, 1.098, 1.1, 1.103, 1.104, 1.099, 1.1, 1.101, 1.107, 1.113, 1.109, 1.105, 1.1, 1.1, 1.099, 1.098, 1.099, 1.099, 1.101, 1.101, 1.101, 1.101, 1.104, 1.108, 1.105, 1.1, 1.105, 1.116] // prettier-ignore
const line = (v: number[]) => v.map((y, i) => `${i ? 'L' : 'M'}${(44 + i * 8.7).toFixed(1)},${(172 - y * 130).toFixed(1)}`).join(' ')
</script>

<template>
  <svg class="curves" viewBox="0 7 877 198" role="img" aria-label="With zero_grad the loss falls and the test accuracy is 85 percent. Without it the loss stays flat and the accuracy is 33 percent.">
    <path class="axis" d="M40,10 V174 H590" />
    <text class="ax" transform="translate(20 92) rotate(-90)">training loss</text>
    <text class="ax" x="315" y="189">training step</text>
    <path class="ok" :d="line(OK)" />
    <path class="bad" :d="line(BAD)" />
    <text class="big hot" x="606" y="34">33%</text>
    <text class="hot" x="692" y="22">without zero_grad()</text>
    <text class="sub" x="692" y="46">accuracy of guessing</text>
    <text class="big" x="606" y="138">85%</text>
    <text x="692" y="126">the full loop</text>
    <text class="sub" x="692" y="150">test accuracy</text>
  </svg>
</template>

<style scoped>
.curves {
  display: block;
  width: 100%;
}
path {
  fill: none;
  stroke-width: 4px;
  stroke-linejoin: round;
}
.axis {
  stroke: var(--outline);
  stroke-width: 2px;
}
.ok {
  stroke: var(--robot-metal);
}
.bad {
  stroke: var(--accent);
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  dominant-baseline: central;
}
.big {
  font-size: 38px;
  font-weight: 700;
}
.hot {
  fill: var(--accent);
}
.sub,
.ax {
  fill: var(--muted);
  font-size: 18px;
}
.ax {
  text-anchor: middle;
}
</style>
