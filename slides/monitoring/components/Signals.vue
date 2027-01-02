<!--
  Four signals on three sets of images, measured with today's drift job on the course model (150, 372 and 150 images).
  Thresholds: KS above 0.15, PSI above 0.25. step 1 opens the last column.
-->
<script setup lang="ts">
defineProps<{ step: number }>()

const ROWS = [
  { name: 'More of the same', sub: 'new images, same generator', ks: '0.10', psi: '0.00', conf: '87%', acc: '93%', bells: [] },
  { name: 'New hands', sub: 'the test set', ks: '0.62', psi: '0.02', conf: '85%', acc: '93%', bells: ['ks'] },
  { name: 'Real hands', sub: 'photos, green table', ks: '1.00', psi: '3.28', conf: '43%', acc: '36%', bells: ['ks', 'psi', 'conf', 'acc'] },
] as const
const COLS = ['ks', 'psi', 'conf'] as const
</script>

<template>
  <table class="signals">
    <thead>
      <tr>
        <th></th>
        <th>The photos<small>biggest KS gap</small></th>
        <th>The answers<small>change in the mix (PSI)</small></th>
        <th>Confidence<small>on average</small></th>
        <th class="truth">Accuracy<small>needs labels</small></th>
      </tr>
    </thead>
    <tbody>
      <tr v-for="r in ROWS" :key="r.name">
        <td class="who">{{ r.name }}<small>{{ r.sub }}</small></td>
        <td v-for="c in COLS" :key="c" :class="{ hot: (r.bells as readonly string[]).includes(c) }"><span>{{ r[c] }}</span><mdi-bell-ring v-if="(r.bells as readonly string[]).includes(c)" /></td>
        <td class="truth" :class="{ hot: (r.bells as readonly string[]).includes('acc') && step > 0 }"><span>{{ step > 0 ? r.acc : '?' }}</span></td>
      </tr>
    </tbody>
  </table>
</template>

<style scoped>
.signals {
  table-layout: fixed;
}
.signals th,
.signals td {
  padding: 0.55rem 0.7rem;
  font-size: 1.7rem;
  line-height: 1.2;
  vertical-align: middle;
}
.signals th {
  color: var(--ink);
  font-size: 1.25rem;
}
.signals th:first-child {
  width: 29%;
}
.signals small {
  display: block;
  color: var(--muted);
  font-size: 1rem;
  font-weight: 400;
}
.signals .who {
  font-size: 1.3rem;
  font-weight: 700;
}
.hot {
  color: var(--accent);
  font-weight: 700;
}
.hot svg {
  display: inline-block;
  margin-left: 0.5rem;
  font-size: 1.4rem;
}
.truth {
  border-left: 2px solid var(--outline);
}
</style>
