<!-- A silver table with the course's broken batch in it: four planted problems. Real hashes, shortened. -->
<script setup lang="ts">
import copy from '../images/hand-rock.jpg'
import lizard from '../images/lizard.jpg'
import truncated from '../images/truncated.jpg'
import unlabeled from '../images/unlabeled.jpg'

defineProps<{ shown: boolean }>()
const ROWS = [
  ['batch-000/rock01-000.png', 'aaafbd5e', 'rock', '300', '300', 'sha256'],
  ['batch-002/img-000.png', 'e31701c2', 'rock', '300', '300', ''],
  ['batch-002/img-001.png', 'ec566990', 'paper', '300', '300', ''],
  ['batch-002/img-002.png', '3c1c7e06', 'scissors', '–', '–', 'size'],
  ['batch-002/img-003.png', 'aaafbd5e', 'rock', '300', '300', 'sha256'],
  ['batch-002/img-004.png', '86313ce0', 'lizard', '300', '300', 'label'],
  ['batch-002/img-005.png', 'cf517bee', '–', '300', '300', 'label'],
  ['batch-002/img-006.png', '509416c4', 'scissors', '300', '300', ''],
]
const FOUND = [
  { src: truncated, title: 'Half a file', text: 'the download stopped' },
  { src: copy, title: 'The same file twice', text: 'same hash, two names' },
  { src: lizard, title: 'Not a lizard', text: 'somebody had fun' },
  { src: unlabeled, title: 'No label', text: 'somebody missed one' },
]
</script>

<template>
  <div class="find">
    <table>
      <thead>
        <tr><th>path</th><th>sha256</th><th>label</th><th>width</th><th>height</th></tr>
      </thead>
      <tbody>
        <tr v-for="r in ROWS" :key="r[0]">
          <td class="path">{{ r[0] }}</td>
          <td class="mono" :class="{ bad: shown && r[5] === 'sha256' }">{{ r[1] }}</td>
          <td :class="{ bad: shown && r[5] === 'label' }">{{ r[2] }}</td>
          <td :class="{ bad: shown && r[5] === 'size' }">{{ r[3] }}</td>
          <td :class="{ bad: shown && r[5] === 'size' }">{{ r[4] }}</td>
        </tr>
      </tbody>
    </table>
    <div class="side">
      <slot v-if="!shown" />
      <div v-for="f in shown ? FOUND : []" :key="f.title" class="found">
        <img :src="f.src" :alt="f.title" />
        <div><b>{{ f.title }}</b><br />{{ f.text }}</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.find {
  display: grid;
  grid-template-columns: 1.9fr 1fr;
  gap: 1.6rem;
}
td,
th {
  padding: 0.5rem 0.6rem !important;
  font-size: 1.12rem;
  white-space: nowrap;
}
.path,
.mono {
  font-family: var(--font-mono);
  font-size: 0.98rem;
}
.bad {
  background: var(--accent);
  color: var(--on-accent);
  font-weight: 700;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
  justify-content: center;
}
.found {
  display: flex;
  gap: 0.9rem;
  align-items: center;
  line-height: 1.3;
}
.found img {
  width: 5.1rem;
  height: 5.1rem;
  border: 2px solid var(--accent);
  border-radius: 4px;
}
.found b {
  font-size: 1.2rem;
}
</style>
