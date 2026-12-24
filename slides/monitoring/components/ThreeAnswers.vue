<!-- What a drift alarm can turn out to be, and what to do about it. -->
<script setup lang="ts">
import real from '../images/real-rock.jpg'
import cgi from '../images/cgi-paper.jpg'
</script>

<template>
  <div class="answers">
    <div>
      <div class="pic black" role="img" aria-label="A completely black photo"></div>
      <h3>1. The data is broken</h3>
      <p>The new app version sends <b>black photos</b>.</p>
      <div class="todo">Fix the app. Do not retrain!</div>
    </div>
    <div>
      <img class="pic" :src="real" alt="A real fist on a green table" />
      <h3>2. The world changed</h3>
      <p>People play with <b>real hands</b>, on a green table.</p>
      <div class="todo hot">Label some, then retrain.</div>
    </div>
    <div>
      <img class="pic" :src="cgi" alt="A computer-made open hand" />
      <h3>3. It is fine</h3>
      <p>New hands, but the model <b>still gets them right</b>.</p>
      <div class="todo">Coffee. Then adjust the bell.</div>
    </div>
  </div>
</template>

<style scoped>
.answers {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 32px;
}
.pic {
  width: 100%;
  height: 185px;
  margin-bottom: 14px;
  border-radius: 6px;
  object-fit: cover;
}
.black {
  border: 2px solid var(--outline);
  background: #000000; /* encoding: a black photo */
}
h3 {
  font-size: 1.45rem !important;
}
p {
  margin: 0 !important;
  font-size: 1.2rem;
}
.todo {
  margin-top: 12px;
  padding-left: 12px;
  border-left: 4px solid var(--outline);
  font-size: 1.3rem;
  font-weight: 700;
}
.todo.hot {
  border-color: var(--accent);
}
</style>
