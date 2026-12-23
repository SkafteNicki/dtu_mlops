<!-- The two quotes are verbatim from the Flickr talk, Velocity 2009. -->
<template>
  <div class="fight">
    <div class="side">
      <Say shout tail="right">It’s not my code, it’s your machines!</Say>
      <div class="who"><Robot mood="angry" arms="point" :size="222" /></div>
      <div class="role"><b>Dev</b>is paid to change things</div>
    </div>
    <svg viewBox="0 0 90 330" role="img" aria-label="A brick wall">
      <rect x="2" y="2" width="86" height="326" />
      <path v-for="r in 10" :key="r" :d="`M2,${r * 30} h86 M${r % 2 ? 45 : 24},${r * 30} v-30 ${r % 2 ? '' : `M66,${r * 30} v-30`}`" />
    </svg>
    <div class="side">
      <Say shout>It’s not my machines, it’s your code!</Say>
      <div class="who"><Robot class="ops" mood="angry" arms="point" flip :size="222" /></div>
      <div class="role"><b>Ops</b>is paid to keep things stable</div>
    </div>
  </div>
</template>

<style scoped>
.fight {
  display: grid;
  grid-template-columns: 1fr 5.6rem 1fr;
  gap: 1rem;
  align-items: end;
}
.side {
  display: flex;
  flex-direction: column;
  align-items: center;
}
.side :deep(.say) {
  font-size: 1.35rem;
}
.who {
  height: 222px;
}
.ops {
  --robot: var(--robot-metal);
}
.role {
  margin-top: 0.4rem;
  font-size: 1.25rem;
}
.role b {
  margin-right: 0.5rem;
  color: var(--accent);
  font-size: 1.6rem;
}
rect {
  fill: var(--surface);
  stroke: var(--ink);
  stroke-width: 4px;
}
path {
  stroke: var(--outline);
  stroke-width: 3px;
}
</style>
