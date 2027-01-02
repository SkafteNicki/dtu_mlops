<!-- Zoom in: region, zone, rack, one machine cut into VMs. europe-west1 has zones b, c and d. -->
<script setup lang="ts">
const VMS = ['somebody', 'you', 'somebody', 'somebody']
</script>

<template>
  <svg class="where" viewBox="0 0 880 356" role="img" aria-label="A region has zones, a zone has racks of machines, a machine is cut into virtual machines, one of them yours">
    <path class="zoom" d="M206,82 L262,8 M206,138 L262,308 M400,144 L476,8 M400,168 L476,308 M598,96 L660,8 M598,142 L660,308" />
    <!-- region -->
    <rect class="box" x="0" y="8" width="220" height="300" rx="6" />
    <text class="head" x="110" y="50">Belgium</text>
    <g v-for="(z, i) in ['b', 'c', 'd']" :key="z">
      <rect class="box zone" :class="{ lit: i === 0 }" x="14" :y="80 + i * 74" width="192" height="60" rx="4" />
      <text class="mono" x="110" :y="116 + i * 74">europe-west1-{{ z }}</text>
    </g>
    <!-- zone: a hall with racks -->
    <rect class="box" x="262" y="8" width="164" height="300" rx="6" />
    <g v-for="c in 3" :key="c">
      <g v-for="r in 9" :key="r">
        <rect class="unit" :class="{ lit: c === 3 && r === 5 }" :x="236 + c * 46" :y="-5 + r * 31" width="36" height="22" rx="2" />
      </g>
    </g>
    <!-- machine -->
    <rect class="box" x="476" y="8" width="136" height="300" rx="6" />
    <g v-for="(v, i) in VMS" :key="i">
      <rect class="vm" :class="{ mine: v === 'you' }" x="490" :y="24 + i * 69" width="108" height="58" rx="4" />
      <text :class="{ on: v === 'you' }" x="544" :y="60 + i * 69">{{ v === 'you' ? 'your VM' : 'a VM' }}</text>
    </g>
    <!-- VM: the software stack -->
    <rect class="box mine-edge" x="660" y="8" width="218" height="300" rx="6" />
    <g v-for="(s, i) in ['your training code', 'PyTorch, CUDA', 'Linux', 'CPU, memory, GPU']" :key="s">
      <rect class="layer" :class="{ mine: i === 0 }" x="674" :y="24 + i * 69" width="190" height="58" rx="4" />
      <text :class="{ on: i === 0 }" x="769" :y="60 + i * 69">{{ s }}</text>
    </g>
    <g class="names">
      <text x="110" y="342">region</text>
      <text x="344" y="342">zone</text>
      <text x="544" y="342">machine</text>
      <text x="769" y="342">virtual machine</text>
    </g>
  </svg>
</template>

<style scoped>
.where {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 20px;
  text-anchor: middle;
}
.mono {
  font-family: var(--font-mono);
  font-size: 18px;
}
.head {
  font-size: 27px;
  font-weight: 600;
}
.names text {
  font-size: 24px;
  font-weight: 600;
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.zone,
.unit,
.vm,
.layer {
  fill: var(--paper);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.lit,
.mine-edge {
  stroke: var(--accent);
  stroke-width: 2.5px;
}
.unit.lit,
.mine {
  fill: var(--accent);
  stroke: var(--accent);
}
.on {
  fill: var(--on-accent);
  font-weight: 600;
}
.zoom {
  fill: none;
  stroke: var(--accent);
  stroke-width: 1.5px;
  stroke-dasharray: 4 5;
}
</style>
