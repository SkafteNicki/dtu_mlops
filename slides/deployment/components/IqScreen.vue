<!-- A score screen where every number is right and the message is wrong. Normal distribution, mean 100, sd 15; P(<80) = 9.12%. -->
<script setup lang="ts">
const X = (v: number) => 20 + ((v - 50) / 100) * 400
const Y = (v: number) => 176 - 150 * Math.exp(-((v - 100) ** 2) / (2 * 15 * 15))
const line = (a: number, b: number) =>
  Array.from({ length: 61 }, (_, i) => a + ((b - a) * i) / 60).map((v) => `${X(v).toFixed(1)},${Y(v).toFixed(1)}`)
const all = `M${line(50, 150).join(' L')}`
const low = `M${X(50)},176 L${line(50, 80).join(' L')} L${X(80)},176 Z`
</script>

<template>
  <div class="screen">
    <div class="bar"><i /><i /><i /><span>your-result</span></div>
    <div class="body">
      <div class="score">Your IQ is 80</div>
      <svg viewBox="0 0 440 206" role="img" aria-label="Bell curve around 100. The area below 80, 9.12 percent, is filled.">
        <path class="low" :d="low" />
        <path class="curve" :d="all" />
        <path class="axis" d="M10,176 H430" />
        <text v-for="t in [60, 80, 100, 120, 140]" :key="t" :x="X(t)" y="194">{{ t }}</text>
        <text class="pct" x="78" y="128">9.12%</text>
      </svg>
      <div class="msg">You are in the <b>top 90.88%</b>!</div>
    </div>
  </div>
</template>

<style scoped>
.screen {
  overflow: hidden;
  border: 2.5px solid var(--outline);
  border-radius: 10px;
}
.bar {
  display: flex;
  gap: 0.45rem;
  align-items: center;
  padding: 0.45rem 0.8rem;
  background: var(--surface);
}
.bar i {
  width: 0.75rem;
  height: 0.75rem;
  border-radius: 50%;
  background: var(--outline);
}
.bar span {
  margin-left: 0.6rem;
  color: var(--muted);
  font-size: 1rem;
}
.body {
  padding: 0.8rem 1.4rem 1.1rem;
  text-align: center;
}
.score {
  font-size: 2rem;
  font-weight: 700;
}
.msg {
  font-size: 1.7rem;
}
svg {
  display: block;
  width: 100%;
}
.curve {
  fill: none;
  stroke: var(--ink);
  stroke-width: 3px;
}
.low {
  fill: var(--accent);
}
.axis {
  stroke: var(--outline);
  stroke-width: 2px;
}
text {
  fill: var(--muted);
  font-family: var(--font-sans);
  font-size: 17px;
  text-anchor: middle;
  dominant-baseline: central;
}
.pct {
  fill: var(--accent);
  font-size: 22px;
  font-weight: 700;
}
.msg b {
  color: var(--accent);
}
</style>
