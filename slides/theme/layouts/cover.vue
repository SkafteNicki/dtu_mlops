<!-- Title slide. `title` and `subtitle` (a one-line teaser) come from the headmatter. `::figure::` slot: the cover figure. -->
<script setup lang="ts">
import { fieldHtml, fieldStyle } from '../setup/field'
</script>

<template>
  <div class="slidev-layout cover">
    <div class="words">
      <div class="kicker">02476 Machine Learning Operations</div>
      <h1 data-frontmatter="title" :style="fieldStyle($frontmatter, 'title')" v-html="fieldHtml($frontmatter.title)" />
      <p v-if="$frontmatter.subtitle" data-frontmatter="subtitle" :style="fieldStyle($frontmatter, 'subtitle')" v-html="fieldHtml($frontmatter.subtitle)" />
      <div class="who">Nicki Skafte Detlefsen<br />Associate Professor, DTU Compute<br />January 2027</div>
    </div>
    <div class="figure"><slot name="figure" /></div>
  </div>
</template>

<style scoped>
.cover {
  display: grid;
  grid-template-columns: 1fr 1.15fr;
  gap: 2.5rem;
  align-items: center;
}
.cover h1 {
  max-width: none;
  margin: 0.4rem 0 0.8rem;
  font-size: 3rem;
  line-height: 1.08;
}
.words > p {
  color: var(--muted);
  font-size: 1.25rem;
}
.who {
  margin-top: 2.2rem;
  font-size: 1rem;
  line-height: 1.5;
}
.figure :deep(img) {
  width: 100%;
  max-height: 25rem;
  border-radius: 8px;
  object-fit: cover;
}
</style>
