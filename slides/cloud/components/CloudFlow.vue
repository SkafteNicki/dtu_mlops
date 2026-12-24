<!-- How today's services fit together, built up in four steps: code, training, data, secrets. -->
<script setup lang="ts">
import paper from '../images/paper.jpg'
import rock from '../images/rock.jpg'
import scissors from '../images/scissors.jpg'

withDefaults(defineProps<{ step?: number }>(), { step: 3 })
const id = `flow-${Math.random().toString(36).slice(2)}`
</script>

<template>
  <svg class="flow" viewBox="0 0 880 398" role="img" aria-label="Code goes through Cloud Build to Artifact Registry; data goes through a Cloud Run job into a bucket; a VM or a Vertex AI custom job uses both to train">
    <defs>
      <marker :id="id" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path class="head" d="M0,0 L10,5 L0,10 z" /></marker>
    </defs>
    <!-- code -->
    <g>
      <rect class="you" x="0" y="50" width="138" height="78" rx="5" />
      <text x="69" y="84">your code</text>
      <text class="sub" x="69" y="109">+ Dockerfile</text>
      <path class="arrow" d="M140,89 H176" :marker-end="`url(#${id})`" />
      <text class="section" x="180" y="38">§ Artifact registry</text>
      <rect class="box" x="180" y="50" width="164" height="78" rx="5" />
      <text x="262" y="84">Cloud Build</text>
      <text class="sub" x="262" y="109">builds the image</text>
      <path class="arrow" d="M346,89 H384" :marker-end="`url(#${id})`" />
      <rect class="box" x="388" y="50" width="184" height="78" rx="5" />
      <text x="480" y="84">Artifact Registry</text>
      <text class="sub" x="480" y="109">stores the image</text>
    </g>
    <!-- training -->
    <g v-if="step >= 1">
      <text class="section" x="626" y="18">§ Compute, § Training</text>
      <rect class="group" x="626" y="28" width="252" height="204" rx="8" />
      <path class="arrow" d="M574,89 H622" :marker-end="`url(#${id})`" />
      <rect class="box" x="640" y="42" width="224" height="78" rx="5" />
      <text x="752" y="75">Compute Engine VM</text>
      <text class="sub" x="752" y="101">you start and stop it</text>
      <rect class="box hl" x="640" y="136" width="224" height="82" rx="5" />
      <text class="on" x="752" y="170">Vertex AI custom job</text>
      <text class="sub on" x="752" y="196">trains and cleans up</text>
    </g>
    <!-- data -->
    <g v-if="step >= 2">
      <image v-for="(photo, i) in [rock, paper, scissors]" :key="i" :href="photo" :x="i * 47" y="292" width="44" height="44" />
      <text class="sub" x="69" y="360">hand photos</text>
      <path class="arrow" d="M144,314 H176" :marker-end="`url(#${id})`" />
      <rect class="box" x="180" y="275" width="164" height="78" rx="5" />
      <text x="262" y="309">Cloud Run job</text>
      <text class="sub" x="262" y="334">the data pipeline</text>
      <path class="arrow" d="M346,314 H384" :marker-end="`url(#${id})`" />
      <text class="section" x="388" y="222">§ Data storage</text>
      <rect class="box" x="388" y="234" width="184" height="160" rx="5" />
      <text x="480" y="266">Bucket</text>
      <text class="mono" x="480" y="295">bronze/</text>
      <text class="mono" x="480" y="319">silver/</text>
      <text class="mono" x="480" y="343">gold/</text>
      <text class="sub" x="480" y="376">versioned</text>
      <path class="arrow" d="M574,290 H600 V177 H622" :marker-end="`url(#${id})`" />
    </g>
    <!-- secrets -->
    <g v-if="step >= 3">
      <text class="section" x="640" y="304">§ Secrets management</text>
      <rect class="box" x="640" y="316" width="224" height="78" rx="5" />
      <text x="752" y="350">Secret Manager</text>
      <text class="sub" x="752" y="375">e.g. W&amp;B key</text>
      <path class="arrow" d="M850,314 V236" :marker-end="`url(#${id})`" />
    </g>
  </svg>
</template>

<style scoped>
.flow {
  display: block;
  width: 100%;
}
text {
  fill: var(--ink);
  font-family: var(--font-sans);
  font-size: 21px;
  font-weight: 600;
  text-anchor: middle;
}
.sub {
  fill: var(--muted);
  font-size: 18px;
  font-weight: 500;
}
.mono {
  font-family: var(--font-mono);
  font-size: 18px;
  font-weight: 400;
}
.section {
  fill: var(--accent);
  font-size: 17px;
  text-anchor: start;
}
.box {
  fill: var(--surface);
  stroke: var(--outline);
  stroke-width: 1.5px;
}
.you {
  fill: none;
  stroke: var(--outline);
  stroke-width: 1.5px;
  stroke-dasharray: 6 5;
}
.group {
  fill: none;
  stroke: var(--outline);
  stroke-width: 1.5px;
  stroke-dasharray: 3 5;
}
.hl {
  fill: var(--accent);
  stroke: var(--accent);
}
.on {
  fill: var(--on-accent);
}
.arrow {
  fill: none;
  stroke: var(--ink);
  stroke-width: 2px;
}
.head {
  fill: var(--ink);
}
</style>
