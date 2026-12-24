<!-- The first real customer: a phone photo with rock, paper and scissors in it, stored upside down. -->
<script setup lang="ts">
defineProps<{ step: number }>()
</script>

<template>
  <div class="grid">
    <div class="frame">
      <PicnicPhoto :class="{ flip: step > 0 && step < 2 }" />
    </div>
    <div class="side">
      <template v-if="step === 0">
        <slot />
      </template>
      <template v-else-if="step === 1">
        <div class="lead">What the server got</div>
        <pre>200 OK
{"class": "<b>rock</b>",
 "confidence": 0.85}</pre>
        <p>The phone was held upside down. It saved the photo like this, with a note: <b>“please rotate”</b>.</p>
        <p>Nobody reads the note.</p>
      </template>
      <template v-else>
        <div class="lead">Read the note, rotate</div>
        <pre>200 OK
{"class": "<b>paper</b>",
 "confidence": 0.67}</pre>
        <p>Same photo, same model. And technically correct, <b>both times</b>.</p>
        <div class="callout">Nothing crashed. <b>200 OK</b> only says that you got an answer.</div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.grid {
  display: grid;
  grid-template-columns: 1.35fr 1fr;
  gap: 1.8rem;
  align-items: center;
}
.frame {
  overflow: hidden;
  border-radius: 8px;
}
svg {
  display: block;
  width: 100%;
  transition: transform 0.6s;
}
.flip {
  transform: rotate(180deg);
}
.side {
  font-size: 1.35rem;
  line-height: 1.35;
}
.lead {
  margin-bottom: 0.6rem;
  font-size: 1.6rem;
  font-weight: 600;
}
pre {
  margin: 0 0 0.9rem;
  padding: 0.8rem 1rem;
  border-left: 3px solid var(--accent);
  border-radius: 4px;
  background: var(--surface);
  font-family: var(--font-mono);
  font-size: 1.25rem;
  line-height: 1.5;
}
pre b {
  color: var(--accent);
}
.callout {
  margin-top: 1rem;
}
</style>
