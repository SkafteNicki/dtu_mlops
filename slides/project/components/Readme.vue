<!-- An example of today's hand-in. Too short, on purpose. -->
<template>
  <div class="file">
    <div class="bar"><mdi-file-document-outline /> README.md</div>
    <div class="txt">
      <h2>Avocado</h2>
      <p><b>Goal.</b> Take a photo of an avocado and get an answer: wait, slice it, mash it, or too late.</p>
      <p><b>Data.</b> 14,710 photos of 478 avocados in five stages, 0.5 GB. We start with 1,500 photos. Later we add our own from the kitchen, and cut them open to get the label.</p>
      <p><b>Model.</b> A pretrained ResNet-18. If it works, we leave it alone.</p>
    </div>
    <div class="count">62 words. You need at least 300.</div>
  </div>
</template>

<style scoped>
.file {
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  overflow: hidden;
}
.bar {
  padding: 0.35rem 0.9rem;
  border-bottom: 1.5px solid var(--outline);
  background: var(--surface);
  font-family: var(--font-mono);
  font-size: 0.95rem;
}
.bar svg {
  display: inline;
  vertical-align: -0.15em;
}
.txt {
  padding: 0.6rem 1.1rem 0.5rem;
  font-size: 1.12rem;
  line-height: 1.33;
}
.txt h2 {
  margin: 0 0 0.3rem;
}
.txt p {
  margin: 0.4rem 0;
}
.count {
  padding: 0.4rem 1.1rem;
  background: var(--accent);
  color: var(--on-accent);
  font-size: 1.1rem;
  font-weight: 600;
}
</style>
