<!-- Bronze, silver, gold with real images from the course dataset. -->
<script setup lang="ts">
import rock from '../images/hand-rock.jpg'
import paper from '../images/twin-2b.jpg'
import scissors from '../images/hand-scissors.jpg'
import broken from '../images/truncated.jpg'
import g1 from '../images/gold-1.png'
import g2 from '../images/gold-2.png'
import g3 from '../images/gold-3.png'
</script>

<template>
  <div class="layers">
    <div class="layer hl">
      <h3>Bronze</h3>
      <p>Exactly as it arrived</p>
      <div class="body">
        <code>images/batch-000/</code>
        <div class="pics"><img :src="rock" alt="rock" /><img :src="paper" alt="paper" /><img :src="scissors" alt="scissors" /></div>
        <code>images/batch-002/</code>
        <div class="pics"><img :src="broken" alt="a half-downloaded image" /><i>…</i></div>
        <code>labels/…/labels.csv</code>
      </div>
      <b>Only add. Never edit.</b>
    </div>
    <div class="to">→</div>
    <div class="layer">
      <h3>Silver</h3>
      <p>One row per image</p>
      <div class="body">
        <table>
          <tbody>
            <tr><th></th><th>label</th><th>split</th></tr>
            <tr><td><img :src="rock" alt="" /></td><td>rock</td><td>train</td></tr>
            <tr><td><img :src="paper" alt="" /></td><td>paper</td><td>test</td></tr>
            <tr><td><img :src="scissors" alt="" /></td><td>scissors</td><td>train</td></tr>
          </tbody>
        </table>
      </div>
      <b>Broken things stop here.</b>
    </div>
    <div class="to">→</div>
    <div class="layer">
      <h3>Gold</h3>
      <p>What the model eats</p>
      <div class="body">
        <code>train.pt</code>
        <div class="pics tiny"><img :src="g1" alt="rock, 64 by 64 pixels" /><img :src="g3" alt="scissors, 64 by 64 pixels" /></div>
        <code>val.pt</code>
        <code>test.pt</code>
        <div class="pics tiny"><img :src="g2" alt="paper, 64 by 64 pixels" /></div>
      </div>
      <b>64 × 64 tensors.</b>
    </div>
  </div>
</template>

<style scoped>
.layers {
  display: grid;
  grid-template-columns: 1fr auto 1fr auto 1fr;
  gap: 0.7rem;
  align-items: stretch;
}
.layer {
  display: flex;
  flex-direction: column;
  height: 22.6rem;
  padding: 0.7rem 1rem;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: var(--surface);
}
.hl {
  border-color: var(--accent);
}
h3 {
  margin: 0 !important;
  font-size: 1.6rem !important;
}
p {
  margin: 0 0 0.6rem !important;
  color: var(--muted);
}
.body {
  display: flex;
  flex: 1;
  flex-direction: column;
  gap: 0.35rem;
}
code {
  padding: 0 !important;
  background: none !important;
  font-size: 1rem !important;
}
.pics {
  display: flex;
  gap: 0.45rem;
  align-items: center;
  margin-bottom: 0.35rem;
}
img {
  width: 4.1rem;
  height: 4.1rem;
  border-radius: 4px;
}
.tiny img {
  image-rendering: pixelated;
}
.pics i {
  color: var(--muted);
  font-size: 1.8rem;
}
.to {
  align-self: center;
  color: var(--accent);
  font-size: 2.2rem;
  font-weight: 700;
}
table img {
  display: block;
  width: 3.3rem;
  height: 3.3rem;
}
td,
th {
  padding: 0.25rem 0.4rem !important;
  font-size: 1.1rem;
}
.layer > b {
  font-size: 1.1rem;
}
.hl > b {
  color: var(--accent);
}
</style>
