<!-- The lineage graph students get in W&B on this day. mode back: from the model to its data. mode forward: from one image onwards. -->
<script setup lang="ts">
import hand from '../images/thumb-5.jpg'

defineProps<{ forward: boolean }>()
const NODES = [
  { id: 'bronze', x: 172, name: 'rps-bronze', v: 'v1', mark: 'the file' },
  { id: 'silver', x: 352, name: 'rps-silver', v: 'v1', mark: 'its row' },
  { id: 'gold', x: 532, name: 'rps-gold', v: 'v1', mark: 'a small copy' },
  { id: 'model', x: 712, name: 'model', v: 'v3', mark: 'learned it' },
]
const RUNS = [
  { x: 334, name: 'build-silver' },
  { x: 514, name: 'build-gold' },
  { x: 694, name: 'train' },
]
</script>

<template>
  <svg viewBox="0 0 877 250" role="img" aria-label="Lineage: images go into bronze, then silver, gold and the model, with the git commit that made each step">
    <defs>
      <marker id="ln-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <g :class="{ hl: forward }">
      <image :href="hand" x="2" y="48" width="104" height="104" />
      <rect class="pic" x="2" y="48" width="104" height="104" />
      <text class="run" x="54" y="172">{{ forward ? 'their photo' : 'an image' }}</text>
    </g>
    <path class="edge" d="M110,100 H166" :marker-end="forward ? 'url(#ln-a)' : undefined" :marker-start="forward ? undefined : 'url(#ln-a)'" />
    <g v-for="r in RUNS" :key="r.name">
      <path class="edge" :d="`M${r.x - 12},100 H${r.x + 14}`" :marker-end="forward ? 'url(#ln-a)' : undefined" :marker-start="forward ? undefined : 'url(#ln-a)'" />
      <path class="tie" :d="`M${r.x + 1},110 V186`" />
      <text class="run" :x="r.x + 1" y="204">{{ r.name }}</text>
      <text class="sha" :x="r.x + 1" y="230">9f2c1ab</text>
    </g>
    <g v-for="n in NODES" :key="n.id" :class="{ hl: forward }">
      <rect :x="n.x" y="56" width="144" height="88" rx="8" />
      <text class="name" :x="n.x + 72" y="88">{{ n.name }}</text>
      <text class="ver" :x="n.x + 72" y="118">{{ n.v }}</text>
      <text v-if="forward" class="mark" :x="n.x + 72" y="30">{{ n.mark }}</text>
    </g>
    <text v-if="!forward" class="mark" x="784" y="30">start here</text>
  </svg>
</template>

<style scoped>
svg {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  text-anchor: middle;
  dominant-baseline: central;
}
rect {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 2px;
}
.pic {
  fill: none;
}
.hl rect {
  stroke: var(--accent);
  stroke-width: 4px;
}
.name {
  font-family: var(--font-mono);
  font-size: 19px;
  font-weight: 700;
}
.ver {
  fill: var(--muted);
  font-size: 20px;
}
.run {
  font-size: 19px;
}
.sha {
  fill: var(--muted);
  font-family: var(--font-mono);
  font-size: 17px;
}
.mark {
  fill: var(--accent);
  font-size: 21px;
  font-weight: 700;
}
.edge {
  stroke: var(--ink);
  stroke-width: 2.5px;
}
.tie {
  stroke: var(--muted);
  stroke-width: 1.5px;
  stroke-dasharray: 4 5;
}
marker path {
  fill: var(--ink);
}
</style>
