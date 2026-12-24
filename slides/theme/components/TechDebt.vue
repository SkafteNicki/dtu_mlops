<!--
  Sculley et al. 2015, Figure 1, redrawn: the small ML code box and everything around it.

    <TechDebt />                                                        plain, "ML Code" in accent
    <TechDebt :highlight="['Monitoring']" />                            another box in accent
    <TechDebt :labels="{ Monitoring: 'Grafana' }" />                    a tool name under a box title

  Cite it: Sculley et al., Hidden Technical Debt in Machine Learning Systems, NeurIPS 2015, Fig. 1 (redrawn).
-->
<script setup lang="ts">
withDefaults(defineProps<{ highlight?: string[]; labels?: Record<string, string> }>(), {
  highlight: () => ['ML Code'],
  labels: () => ({}),
})

// Grid lines: column start / column end / row start / row end, on a 24 x 12 grid that follows the original layout.
const BOXES: [string, string][] = [
  ['Configuration', '1 / 5 / 2 / 12'],
  ['Data Collection', '5 / 9 / 2 / 7'],
  ['Feature Extraction', '5 / 11 / 7 / 13'],
  ['Data Verification', '9 / 13 / 1 / 6'],
  ['ML Code', '11 / 13 / 6 / 8'],
  ['Machine Resource Management', '13 / 18 / 1 / 6'],
  ['Analysis Tools', '13 / 18 / 6 / 9'],
  ['Process Management Tools', '11 / 18 / 9 / 13'],
  ['Serving Infrastructure', '18 / 22 / 1 / 13'],
  ['Monitoring', '22 / 26 / 2 / 9'],
]
const area = (spec: string) => {
  const [c0, c1, r0, r1] = spec.split(' / ')
  return { gridColumn: `${c0} / ${c1}`, gridRow: `${r0} / ${r1}` }
}
</script>

<template>
  <div class="debt" role="img" aria-label="The ML code is a small box surrounded by much larger infrastructure boxes">
    <div v-for="[name, spec] in BOXES" :key="name" :style="area(spec)" :class="{ hl: highlight.includes(name), ml: name === 'ML Code' }">
      <span>{{ name }}</span>
      <small v-if="labels[name]">{{ labels[name] }}</small>
    </div>
  </div>
</template>

<style scoped>
.debt {
  display: grid;
  grid-template-rows: repeat(12, 1.55rem);
  grid-template-columns: repeat(25, 1fr);
  gap: 5px;
}
.debt > div {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 0 0.3rem;
  border: 1px solid var(--outline);
  background: var(--surface);
  font-size: 1rem;
  line-height: 1.15;
  text-align: center;
}
.debt > .ml {
  padding: 0;
  font-size: 0.84rem;
  font-weight: 700;
}
.debt > .hl {
  border-color: var(--accent);
  background: var(--accent);
  color: var(--on-accent);
}
small {
  margin-top: 0.25rem;
  color: var(--accent);
  font-size: 0.95rem;
  font-weight: 600;
}
.hl small {
  color: inherit;
}
</style>
