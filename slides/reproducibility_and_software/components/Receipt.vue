<!-- pyproject.toml is a wish, uv.lock is the receipt. Real numbers from the lecture's own Rock-Paper-Scissors project. -->
<template>
  <div class="pair">
    <div class="side">
      <h3>pyproject.toml <span>the shopping list</span></h3>
      <slot name="wish" />
    </div>
    <div class="arrow">uv lock<br /><b>→</b></div>
    <div class="side">
      <h3>uv.lock <span>the receipt</span></h3>
      <div class="roll">
        <div v-for="[n, v] in [['torch', '2.16.0'], ['sympy', '1.14.0'], ['mpmath', '1.3.0'], ['pillow', '13.0.0']]" :key="n" class="line"><span>{{ n }}</span><i /><span>{{ v }}</span></div>
        <div class="dim">⋮</div>
        <div class="total"><span>TOTAL</span><i /><span>52 packages</span></div>
        <div class="dim">with a hash for every file</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pair { display: grid; grid-template-columns: 1.1fr 6rem 1fr; gap: 0.6rem; align-items: center; }
h3 { margin-bottom: 0.5rem; font-size: 1.4rem; }
h3 span { margin-left: 0.4rem; color: var(--muted); font-weight: 400; }
.arrow { font-family: var(--font-mono); font-size: 1rem; text-align: center; }
.arrow b { color: var(--accent); font-size: 2.4rem; line-height: 1; }
.roll { padding: 1.1rem 1.2rem 1.5rem; background: #f4efe6; clip-path: polygon(0 0, 100% 0, 100% 97%, 95% 100%, 90% 97%, 85% 100%, 80% 97%, 75% 100%, 70% 97%, 65% 100%, 60% 97%, 55% 100%, 50% 97%, 45% 100%, 40% 97%, 35% 100%, 30% 97%, 25% 100%, 20% 97%, 15% 100%, 10% 97%, 5% 100%, 0 97%); color: #1a1718; font-family: var(--font-mono); font-size: 1.1rem; } /* encoding: receipt paper */
.line, .total { display: flex; gap: 0.6rem; align-items: baseline; }
i { flex: 1; border-bottom: 2px dotted #a8a09c; } /* encoding: receipt paper */
.dim { color: #5c5657; font-size: 1rem; text-align: center; } /* encoding: receipt paper */
.total { margin: 0.2rem 0 0.4rem; padding-top: 0.4rem; border-top: 2px solid #1a1718; font-size: 1.35rem; font-weight: 700; } /* encoding: receipt paper */
</style>
