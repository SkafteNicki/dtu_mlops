<!-- Six bugs in our own code: what each does to the accuracy, and which of four tests notices it. Two clicks. -->
<script setup lang="ts">
import { computed } from 'vue'
import { useSlideContext } from '@slidev/client'
// src: exp/bugs.py, mean test accuracy over seeds 0, 1 and 2; the test results are the same for all three seeds
const TESTS = ['code', 'data', 'training', 'behaviour']
const BUGS = [
  { t: 'Last layer copied from MNIST, 10 outputs', acc: 77, hit: 0 },
  { t: 'Forgot to divide the pixels by 255', acc: 93, hit: 1 },
  { t: 'One softmax too many before the loss', acc: 86, hit: 2 },
  { t: 'Forgot model.eval()', acc: 81, hit: 3 },
  { t: 'Class names in the wrong order', acc: 41, hit: 3 },
  { t: 'Shuffled the labels, but not the images', acc: 33, hit: 3 },
]
const { $clicks } = useSlideContext()
const step = computed(() => $clicks.value)
</script>

<template>
  <table class="matrix">
    <thead>
      <tr>
        <th class="first">We planted one bug at a time</th>
        <th class="c wide">accuracy<br /><small>no bug: 85%</small></th>
        <th v-for="t in TESTS" :key="t" class="c test">{{ t }}<br />test</th>
      </tr>
    </thead>
    <tbody>
      <tr v-for="b in BUGS" :key="b.t">
        <td class="bug">{{ b.t }}</td>
        <td class="c acc"><template v-if="step > 0">{{ b.acc }}%</template><i v-else>?</i></td>
        <td v-for="(t, i) in TESTS" :key="t" class="c"><i v-if="step < 2">?</i><b v-else-if="b.hit === i" class="hit">caught</b><i v-else>passed</i></td>
      </tr>
    </tbody>
  </table>
</template>

<style scoped>
.matrix {
  table-layout: fixed;
  font-size: 1.2rem !important;
}
.matrix th,
.matrix td {
  height: 2.7rem;
  padding: 0.15rem 0.5rem !important;
}
th {
  color: var(--ink) !important;
  font-size: 1.12rem;
  line-height: 1.2;
}
small {
  color: var(--muted);
  font-size: 0.9rem;
  font-weight: 400;
}
.first {
  width: 23.4rem;
}
.bug {
  font-weight: 600;
}
.c {
  text-align: center !important;
}
.acc {
  font-size: 1.35rem;
  font-weight: 700;
}
i {
  color: var(--muted);
  font-style: normal;
}
.hit {
  display: inline-block;
  padding: 0.12rem 0.7rem;
  border-radius: 99px;
  background: var(--accent);
  color: var(--on-accent);
}
.wide {
  width: 7rem;
}
</style>
