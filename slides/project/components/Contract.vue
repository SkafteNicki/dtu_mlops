<!-- The job as a contract, with the model itself as the first colleague you meet. -->
<template>
  <div class="hire">
    <div class="paper">
      <div class="head">Employment contract</div>
      <dl>
        <dt>Position</dt><dd>MLOps engineers, <b>3 to 5</b> of you</dd>
        <dt>First job</dt><dd><b>Develop an MLOps pipeline</b> that solves one task</dd>
        <dt>Judged on</dt><dd><b>How well you use the tools</b> from the course</dd>
        <dt>Not judged on</dt><dd >How great the model is</dd>
        <dt>Duration</dt><dd>Six days</dd>
        <dt>Salary</dt><dd>5 ECTS. Equity: 0%</dd>
      </dl>
      <div class="sign"><span>Your group</span><span class="stamp">HIRED</span></div>
    </div>
    <div class="model">
      <Say tail="left">Hi! I'm the model.</Say>
      <Say tail="left">Apparently I don't matter.</Say>
      <Robot mood="worried" arms="shrug" :size="225" />
    </div>
  </div>
</template>

<style scoped>
.hire {
  display: grid;
  grid-template-columns: 1.95fr 1fr;
  gap: 2.4rem;
  align-items: center;
}
.paper {
  position: relative;
  padding: 0.8rem 1.6rem 0.9rem;
  border: 1.5px solid var(--outline);
  background: var(--surface);
  transform: rotate(-0.8deg);
}
.head {
  margin-bottom: 0.6rem;
  padding-bottom: 0.45rem;
  border-bottom: 2px solid var(--ink);
  font-size: 1.55rem;
  font-weight: 700;
}
dl {
  display: grid;
  grid-template-columns: 8.4rem 1fr;
  margin: 0;
  font-size: 1.28rem;
  line-height: 1.25;
}
dt,
dd {
  margin: 0;
  padding: 0.32rem 0;
}
dt {
  color: var(--muted);
}
.sign {
  display: flex;
  align-items: end;
  justify-content: space-between;
  margin-top: 0.6rem;
}
.sign span:first-child {
  width: 15rem;
  padding-top: 0.2rem;
  border-top: 1.5px solid var(--ink);
  color: var(--muted);
  font-size: 1.05rem;
}
.stamp {
  padding: 0.1rem 0.9rem;
  border: 4px solid var(--accent);
  border-radius: 6px;
  color: var(--accent);
  font-size: 1.9rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  transform: rotate(-7deg);
}
.model {
  display: flex;
  flex-direction: column;
  align-items: center;
}
</style>
