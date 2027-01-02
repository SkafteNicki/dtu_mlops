<!--
  A multiple-choice question for the room. The first click reveals the answer (and the explanation in the slot).

    <Quiz :options="['Shadow', 'Canary', 'A/B test']" :answer="1">
    Only a small share of users is at risk while you watch the error rate.
    </Quiz>

  `answer` is the 0-based index, or a list of indices. The question itself is the slide title.
  `at` is the click that reveals it, if something else is revealed first.
-->
<script setup lang="ts">
import { computed } from 'vue'
import { useSlideContext } from '@slidev/client'

const props = withDefaults(
  defineProps<{ options: string[]; answer: number | number[]; at?: number; columns?: number }>(),
  { at: 1, columns: 2 },
)
const { $clicks } = useSlideContext()
const shown = computed(() => $clicks.value >= props.at)
const right = computed(() => (Array.isArray(props.answer) ? props.answer : [props.answer]))
</script>

<template>
  <div class="quiz">
    <div class="options" :style="{ gridTemplateColumns: `repeat(${columns}, 1fr)` }">
      <div v-for="(o, i) in options" :key="i" class="option" :class="{ right: shown && right.includes(i), wrong: shown && !right.includes(i) }">
        <b>{{ 'ABCDEFGH'[i] }}</b>
        <span :data-visual-prop="`options.${i}`">{{ o }}</span>
      </div>
    </div>
    <div v-click="at" class="why callout"><slot /></div>
  </div>
</template>

<style scoped>
.options {
  display: grid;
  gap: 1rem;
}
.option {
  display: flex;
  gap: 0.9rem;
  align-items: center;
  padding: 1.25rem 1.3rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  font-size: 1.45rem;
  line-height: 1.25;
  transition: all 0.25s;
}
.option b {
  color: var(--accent);
  font-size: 1.9rem;
}
.right {
  border-color: var(--accent);
  background: var(--accent);
  color: var(--on-accent);
}
.right b {
  color: inherit;
}
.wrong {
  opacity: 0.45;
}
.why {
  margin-top: 1.3rem;
  font-size: 1.3rem;
}
</style>
