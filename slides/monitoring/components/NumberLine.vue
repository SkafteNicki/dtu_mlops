<!-- One number per photo: the mean of its red values. Dots: 61 quantiles of the training images and of 150 real photos. -->
<script setup lang="ts">
import { bright } from './data'
import cr from '../images/cgi-rock.jpg'
import cp from '../images/cgi-paper.jpg'
import cs from '../images/cgi-scissors.jpg'
import rr from '../images/real-rock.jpg'
import rp from '../images/real-paper.jpg'
import rs from '../images/real-scissors.jpg'

defineProps<{ step: number }>()

const x = (v: number) => 30 + v * 816
const REAL = [
  { img: rs, v: 0.29, n: '0.29' },
  { img: rr, v: 0.33, n: '0.33' },
  { img: rp, v: 0.32, n: '0.32' },
]
const CGI = [
  { img: cs, v: 0.81, n: '0.81' },
  { img: cr, v: 0.83, n: '0.83' },
  { img: cp, v: 0.87, n: '0.87' },
]
/** Stack dots that fall in the same bin, so the strip reads as a histogram. */
const stack = (vals: number[]) => {
  const n: Record<number, number> = {}
  return vals.map((v) => {
    const b = Math.round(v / 0.0125)
    n[b] = (n[b] ?? 0) + 1
    return { x: x(b * 0.0125), y: 296 - n[b] * 9.5 }
  })
}
</script>

<template>
  <svg class="line" viewBox="0 0 876 338" role="img" aria-label="Training images have a brightness between 0.7 and 1. Real photos lie between 0.24 and 0.6. The two groups do not overlap.">
    <g v-if="step > 0">
      <g v-for="(c, i) in REAL" :key="i">
        <image :href="c.img" :x="46 + i * 160" y="26" width="152" height="101" />
        <text class="num red" :x="122 + i * 160" y="146">{{ c.n }}</text>
      </g>
      <text class="title" x="46" y="10">photos of real hands</text>
      <circle v-for="(d, i) in stack(bright.photos)" :key="i" class="dot red" :cx="d.x" :cy="d.y" r="4.3" />
    </g>
    <g v-for="(c, i) in CGI" :key="i">
      <image :href="c.img" :x="548 + i * 109" y="26" width="101" height="101" />
      <text class="num" :x="598 + i * 109" y="146">{{ c.n }}</text>
    </g>
    <text class="title" x="548" y="10">training images</text>
    <circle v-for="(d, i) in stack(bright.reference)" :key="i" class="dot" :cx="d.x" :cy="d.y" r="4.3" />
    <line class="axis" :x1="x(0)" :x2="x(1)" y1="296" y2="296" />
    <g v-for="t in [0, 0.25, 0.5, 0.75, 1]" :key="t">
      <line class="axis" :x1="x(t)" :x2="x(t)" y1="296" y2="303" />
      <text class="tick" :x="x(t)" y="319">{{ t }}</text>
    </g>
    <text class="tick start" x="52" y="319">dark</text>
    <text class="tick end" x="836" y="319">bright</text>
  </svg>
</template>

<style scoped>
.line {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
.title {
  font-size: 20px;
  font-weight: 600;
  text-anchor: start;
}
.num {
  font-size: 23px;
  font-weight: 700;
}
.tick {
  fill: var(--muted);
  font-size: 18px;
}
.start {
  text-anchor: start;
}
.end {
  text-anchor: end;
}
.axis {
  stroke: var(--outline);
  stroke-width: 2px;
}
.dot {
  fill: var(--ink);
}
.red {
  fill: var(--accent);
}
</style>
