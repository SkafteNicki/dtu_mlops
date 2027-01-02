---
theme: ../theme
title: Project work
subtitle: A small model in a big machine.
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: project
duration: 25min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---

<h1>Congratulations, you are hired</h1>
<div class="hire mt-1">
  <div class="paper">
    <div class="head">Employment contract</div>
    <dl>
      <dt>Position</dt><dd>MLOps engineers, <strong>3 to 5</strong> of you</dd>
      <dt>First job</dt><dd><strong>Develop an MLOps pipeline</strong> that solves one task</dd>
      <dt>Judged on</dt><dd><strong>How well you use the tools</strong> from the course</dd>
      <dt>Not judged on</dt><dd >How great the model is</dd>
      <dt>Duration</dt><dd>Six days</dd>
      <dt>Salary</dt><dd>5 ECTS. Equity: 0%</dd>
    </dl>
    <div class="sign"><span>Your group</span><span class="stamp">HIRED</span></div>
  </div>
  <div class="model">
    <Say tail="left">Hi! I’m the model.</Say>
    <Say tail="left">Apparently I don’t matter.</Say>
    <Robot mood="worried" arms="shrug" :size="225" />
  </div>
</div>

<style>
.hire { display: grid; grid-template-columns: 1.95fr 1fr; gap: 2.4rem; align-items: center; }
.hire .paper { position: relative; padding: 0.8rem 1.6rem 0.9rem; border: 1.5px solid var(--outline); background: var(--surface); transform: rotate(-0.8deg); }
.hire .head { margin-bottom: 0.6rem; padding-bottom: 0.45rem; border-bottom: 2px solid var(--ink); font-size: 1.55rem; font-weight: 700; }
.hire dl { display: grid; grid-template-columns: 8.4rem 1fr; margin: 0; font-size: 1.28rem; line-height: 1.25; }
.hire dt, .hire dd { margin: 0; padding: 0.32rem 0; }
.hire dt { color: var(--muted); }
.hire .sign { display: flex; align-items: end; justify-content: space-between; margin-top: 0.6rem; }
.hire .sign span:first-child { width: 15rem; padding-top: 0.2rem; border-top: 1.5px solid var(--ink); color: var(--muted); font-size: 1.05rem; }
.hire .stamp { padding: 0.1rem 0.9rem; border: 4px solid var(--accent); border-radius: 6px; color: var(--accent); font-size: 1.9rem; font-weight: 700; letter-spacing: 0.08em; transform: rotate(-7deg); }
.hire .model { display: flex; flex-direction: column; align-items: center; }
</style>

<!--
- You (and your group) are just hired as MLOps engineers at a start-up. In 20 minutes you start working.
-->

---
clicks: 1
---

<h1>The start-up sells one answer: is it ripe?</h1>
<div class="text-xl mb-3">
<p>Same avocado, five different days. <strong>Hands up:</strong> which one is ready for guacamole?</p>
</div>
<EatToday :shown="$clicks > 0" />
<div v-if="$clicks > 0" class="text-xl mt-4">
<p><strong>C.</strong> And A is the same avocado, a week too late. You just labelled your first data.</p>
</div>
<div v-else class="text-xl mt-4">
<p>One of them is a week <strong>too late</strong>.</p>
</div>
<div class="footline">[1] Xavier et al., 2024, CC BY 4.0: avocado no. 35, stored at 10 °C. Our “Mash it” is their stage 4: soft to the touch.</div>

<!--
- This is our example project for the next 15 minutes: from idea to deployed.
-->

---

<h1>The model took one minute</h1>
<OneMinute />
<div class="grid grid-cols-[1fr_1fr_1fr_1.5fr] gap-6 mt-5 items-start">
<div class="stat"><div class="n">1,549</div><div>photos to start with</div></div>
<div class="stat"><div class="n">64 s</div><div>on a laptop, no GPU</div></div>
<div class="stat"><div class="n">69%</div><div>of the stages right</div></div>
<div class="callout">
<blockquote>
<p>“Keep the first model simple and get the <strong>infrastructure</strong> right.”</p>
</blockquote>
<p>Google, Rules of ML [2]</p>
</div>
</div>
<div class="footline">Our measurement: frozen ResNet-18 plus logistic regression, tested on avocados it has not seen. Photos: [1]. [2] Rule #4.</div>

<style>
.stat { display: flex; flex-direction: column; font-size: 1.15rem; line-height: 1.3; }
.stat .n { font-weight: 700; color: var(--accent); font-size: 2.5rem; line-height: 1.15; }
.callout blockquote { margin: 0; padding: 0; border: 0; font-size: 1.2rem; }
.callout p { margin: 0; }
</style>

<!--
- It is a mediocre model, and it would happily feed you a rotten avocado. For this course it is good enough.
- 97% of the answers are at most one stage off.
-->

---

<h1>Then the shop changes supplier</h1>
<NotRipe :lines="['Monday. The shop has a new supplier', 'Thursday. It is soft', 'Not ripe.', 'Next week. It is fluffy', 'Still not ripe.']" />
<div class="callout mt-4 text-xl">
<p>We showed our model <strong>ten avocados</strong> from this basket. It would not eat a single one.</p>
</div>
<div class="footline">[3] Fuerte “remains green, even when ripe”. Our test: ten crops of the photo, 9 × “not ripe” and 1 × “almost”. We do not know how ripe they were. Photo: [4], CC BY 4.0.</div>

<!--
- Nothing crashed. It only learned what one variety looks like.
- Ask: how would you find out? Somebody has to cut it open.
-->

---

<h1>So the project is the loop, not the model</h1>
<div class="grid grid-cols-[13rem_1fr] gap-0 items-center">
<div class="text-xl">
<p>Make the <strong>second lap</strong> boring: new photos in, new model out.</p>
<div class="col mt-6">
<p><strong>This week:</strong> from Data to Package</p>
</div>
<div class="col">
<p><strong>Next week:</strong> Deploy, with tests and the cloud</p>
</div>
<div class="col">
<p><strong>Week 3:</strong> Monitor, Feedback</p>
</div>
</div>
<LifecycleLoop
  class="wide"
  :size="425"
  center="again!"
  :notes="{ Data: 'photos of avocados', Experiment: 'logged runs', Train: 'one minute', Evaluate: '69%', Package: 'Docker', Deploy: 'an API', Monitor: 'all “not ripe”?', Feedback: 'cut it open' }"
/>
</div>

<style>
.wide { max-width: none; margin: 0 0 0 -2.2rem; }
</style>

<!--
- You have the foundations from this week. CI, cloud and deployment come next week, monitoring in week 3.
-->

---
clicks: 1
---

<h1>Pick a project that feels too small</h1>
<div class="text-xl mb-4">
<p>Thesis students guessed how many days they had left. <strong>Your guess:</strong> what happened?</p>
</div>
<Thesis :shown="$clicks > 0" />
<div class="callout mt-4 text-xl" :class="{ invisible: $clicks < 1 }">
<p>Later than their own <strong>worst case</strong>. Start small, and add to it when you have time.</p>
</div>
<div class="footline">[5] Buehler, Griffin & Ross, 1994, Study 1: averages for the 33 students who finished.</div>

<!--
- Four more had still not handed in two semesters later. They are not in the average.
-->

---
clicks: 1
---

<h1>Find your sweet spot! Which idea would you pick?</h1>
<SweetSpot :shown="$clicks > 0" />
<div v-if="$clicks > 0" class="callout mt-4 text-xl">
<p><strong>D.</strong> Now ask the four questions about your own idea.</p>
</div>
<Discuss v-else label="With your group · 1 min" class="mt-4">
<p>The avocado passes all four questions. <strong>Which other idea does?</strong></p>
</Discuss>
<div class="footline">[1] Avocado photos. [6] Medical Segmentation Decathlon: 7 GB. [7] MONAI model zoo. [8] Danish day-ahead prices, open data.</div>

<!--
- B can work with a subset, but you will never get feedback from a user.
- The price model will be bad. That is fine: we do not grade it.
-->

---

<h1>An open-source framework can usually get you 80% of the way</h1>
<div class="grid grid-cols-[1.3fr_1fr] gap-8">
<HfSearch />
<div class="where text-xl">
<div class="col hl">
<p><strong>Data:</strong> <a href="https://huggingface.co/datasets">Hugging Face</a>, <a href="https://www.kaggle.com/datasets">Kaggle</a></p>
</div>
<div class="col">
<p><strong>Frameworks:</strong> <a href="https://landscape.pytorch.org/">PyTorch landscape</a>, 134 to choose from</p>
</div>
<div class="col">
<p><strong>Ideas:</strong> “Used by” on the GitHub page of a framework you like</p>
</div>
<div class="callout">
<p><strong>Find the original.</strong> This copy has a third of the photos missing, and no licence.</p>
</div>
</div>
</div>
<div class="footline">Screenshot: huggingface.co, 24 December 2026. Second result: about 9,900 of the 14,710 photos in [1]. 80% is my rule of thumb; for the rest, see “glue code” in [9].</div>

<style>
.where { display: flex; flex-direction: column; justify-content: space-between; }
.where p { margin: 0; }
</style>

<!--
- 23 datasets for avocado. One of them is Minecraft.
- Question 3 in the report asks which frameworks from outside the course you used.
-->

---

<h1>Do not wait for the data person</h1>
<TwoPlans />
<div class="mt-3 text-xl">
<p><strong>One bad run:</strong> ten photos in, any number out, on everybody’s laptop.</p>
</div>

<!--
- Replace the bad parts later, one pull request at a time.
- Swap or review across lanes: in the end everybody should be able to explain the whole project.
-->

---

<h1>Agree before you disagree</h1>
<div class="grid grid-cols-[minmax(0,2.5fr)_minmax(0,1fr)] gap-7 items-stretch">
<div class="form">
<div class="head"><span>We, the group</span> <span class="blank"></span> <span>, agree:</span></div>
<div class="line"><strong>We work</strong><span>where, and from when to when</span></div>
<div class="line"><strong>We start each day with</strong><span>ten minutes: done, next, stuck</span></div>
<div class="line"><strong>Stuck for 30 minutes?</strong><span>say it out loud</span></div>
<div class="line"><strong>Nothing reaches main</strong><span>before somebody else has read it</span></div>
<div class="line"><strong>Sick, or busy?</strong><span>tell the group the same day</span></div>
<div class="line last">
  <strong>Our ambition</strong>
  <div class="boxes"><div><i></i><span>pass and sleep</span></div><div><i></i><span>for the CV</span></div><div><i></i><span>sell it to Netto</span></div></div>
</div>
</div>
<div class="flex flex-col justify-between">
<div class="text-xl">
<p>There is still only one failure mode: <strong>group dynamics</strong>.</p>
<p>Trouble? Tell me <strong>early</strong>, not on the 21st.</p>
</div>
<Discuss label="After the lecture">
<p>5 minutes. Fill it in <strong>before</strong> you code.</p>
</Discuss>
</div>
</div>

<style>
.form { padding: 0.9rem 1.5rem 0.7rem; border: 1.5px solid var(--outline); background: var(--surface); }
.form .head { padding-bottom: 0.5rem; border-bottom: 2px solid var(--ink); font-size: 1.45rem; font-weight: 700; }
.form .blank { display: inline-block; width: 9rem; border-bottom: 1.5px dashed var(--muted); }
.form .line { display: grid; grid-template-columns: 13.8rem 1fr; align-items: baseline; padding: 0.6rem 0; border-bottom: 1px dashed var(--outline); font-size: 1.22rem; line-height: 1.35; }
.form .last { grid-template-columns: 8.2rem 1fr; border: 0; }
.form .boxes { display: flex; gap: 0.9rem; white-space: nowrap; }
.form i { display: inline-block; width: 1.05rem; height: 1.05rem; margin-right: 0.35rem; border: 2px solid var(--ink); vertical-align: -0.12rem; }
</style>

<!--
- Put it in the repository. It is easier to point at a file than at a person.
-->

---

<h1>Using agents? Pick one skill pack for the group</h1>
<div class="grid grid-cols-[1fr_1.7fr] gap-8">
<div class="panel">
  <Say tail="left">I refactored the project while you had lunch.</Say>
  <div class="you">Great! On which branch?</div>
  <Say tail="left" shout>main</Say>
  <Robot mood="smug" arms="hips" badge="+8,214" :size="190" />
</div>
<div>
<div class="text-xl mb-4">
<p><strong>No agents at all?</strong> Fine. Otherwise, choose one of these five:</p>
</div>
<div class="packs">
<p><a href="https://github.com/obra/superpowers">superpowers</a> <a href="https://github.com/github/spec-kit">spec-kit</a> <a href="https://github.com/mattpocock/skills">Pocock</a> <a href="https://github.com/addyosmani/agent-skills">Osmani</a> <a href="https://github.com/michael-denyer/pstack-claude">pstack</a></p>
</div>
<ol class="steps text-xl mt-4">
<li><strong>Commit the pack</strong> and its config to the repository.</li>
<li><strong>Start the agent inside your course folder.</strong> Each of you hands in your own traces.</li>
<li><strong>Read what it wrote</strong> before you merge. You explain it, not the agent.</li>
<li><strong>Write the report in your own words,</strong> and say how you used AI (question 31).</li>
</ol>
</div>
</div>

<!-- todo: the skill pack rule (spec issue 682, section 6) must be on the project page before the lecture; if not, drop the pack names and step 1 -->
<div class="footline">The rules: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page. The AGENTS.md in our template helps, but it is not a skill pack.</div>

<style>
.panel { display: flex; flex-direction: column; align-items: flex-start; height: 25.4rem; padding: 0.9rem 1rem 0; border: 2.5px solid var(--ink); border-radius: 6px; background: var(--surface); }
.panel :deep(.say) { align-self: flex-start; font-size: 1.25rem; }
.panel .you { align-self: flex-end; margin-bottom: 0.7rem; padding: 0.5rem 0.95rem; border-radius: 16px; background: var(--ink); color: var(--paper); font-size: 1.25rem; font-weight: 500; }
.panel :deep(.robot) { margin-top: auto; }
.packs p { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0; }
.packs a { padding: 0.3rem 0.65rem; border: 2px solid var(--accent); border-radius: 6px; color: var(--ink); font-size: 1.15rem; font-weight: 600; text-decoration: none; }
</style>

<!--
- A skill pack makes the agent plan, test and review. That is the difference between agentic engineering and vibe coding.
- Made your own pack? Ask me first.
-->

---

<h1>We look at the machine, not the model</h1>
<LookAt />

---

<h1>Six days, and more boxes than you need</h1>
<div class="six-days">
<div class="days">
  <div class="day due"><span class="date">Fri 8</span><strong>Get going</strong><span>idea, repo, first code</span><span class="tagline">Hand in: link</span></div>
  <div class="day"><span class="date">Thu 14</span><strong>Catch up</strong><span>finish week 1, start week 2</span></div>
  <div class="day"><span class="date">Fri 15</span><strong>Go online</strong><span>CI, cloud, a deployed API</span></div>
  <div class="day"><span class="date">Wed 20</span><strong>Watch it</strong><span>begin on week 3 and the report</span></div>
  <div class="day"><span class="date">Thu 21</span><strong>Draw it</strong><span>one figure of the whole system</span></div>
  <div class="day due"><span class="date">Fri 22</span><strong>Finish</strong><span>the report, and your own agent traces</span><span class="tagline">By midnight</span></div>
</div>
<div class="list">
  <div>
    <h3>Week 1</h3>
    <div class="boxes"><i v-for="k in 20" :key="k"></i></div>
    <div class="sub">git, Docker, configs, logging</div>
  </div>
  <div>
    <h3>Week 2</h3>
    <div class="boxes"><i v-for="k in 18" :key="k"></i></div>
    <div class="sub">tests, CI, cloud, API</div>
  </div>
  <div>
    <h3>Week 3</h3>
    <div class="boxes"><i v-for="k in 9" :key="k"></i></div>
    <div class="sub">monitoring, closing the loop</div>
  </div>
  <div>
    <h3>Extra</h3>
    <div class="boxes"><i v-for="k in 6" :key="k"></i></div>
    <div class="sub">documentation, a drawing</div>
  </div>
</div>
</div>
<div class="callout mt-4 text-xl">
<p>You do not need to do everything to pass. The <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/#project-checklist">checklist</a> is <strong>exhaustive</strong>, not exhausting.</p>
</div>

<style>
.six-days .days { display: grid; grid-template-columns: repeat(6, 1fr); gap: 0.6rem; }
.six-days .day { display: flex; flex-direction: column; height: 11.6rem; padding: 0.55rem 0.7rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); font-size: 1.12rem; line-height: 1.25; }
.six-days .day strong { margin-bottom: 0.25rem; font-size: 1.4rem; }
.six-days .date { color: var(--muted); }
.six-days .due { border-color: var(--accent); }
.six-days .tagline { margin: auto -0.7rem -0.55rem; padding: 0.35rem 0.7rem; background: var(--accent); color: var(--on-accent); font-size: 1.02rem; font-weight: 600; }
.six-days .list { display: grid; grid-template-columns: 20fr 18fr 13fr 11fr; gap: 1.3rem; margin-top: 1.1rem; }
.six-days .list h3 { margin: 0 0 0.3rem; }
.six-days .boxes { display: flex; flex-wrap: wrap; gap: 0.3rem; align-content: flex-start; height: 3.1rem; }
.six-days i { width: 1.3rem; height: 1.3rem; border: 2px solid var(--ink); border-radius: 3px; }
.six-days .sub { margin-top: 0.25rem; color: var(--muted); font-size: 1.05rem; line-height: 1.25; }
</style>

<!--
- We look at all repositories before Monday and again around the 15th, and write to you if we are worried.
- By the 22nd at midnight: code and report on main, and your own agent traces on DTU Learn.
-->

---

<h1>Today: one repository, one link, 300 words</h1>
<div class="grid grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] gap-8">
<div>
<ol class="steps text-xl">
<li><strong>Agree</strong> on an idea, and on how you work.</li>
<li><div><strong>Create a public repository</strong> from the template:</div>

```bash
uvx cookiecutter \
  https://github.com/SkafteNicki/mlops_template
```

</li>
<li><strong>Write 300 words or more</strong> in the README: goal, data, model.</li>
<li><strong>Hand in the link</strong> on DTU Learn, as a group.</li>
<li><strong>Get one bad run.</strong> Then go home, it is Friday.</li>
</ol>
</div>
<div class="file">
  <div class="bar"><mdi-file-document-outline /> <span>README.md</span></div>
  <div class="txt">
    <h2>Avocado</h2>
    <p><strong>Goal.</strong> Take a photo of an avocado and get an answer: wait, slice it, mash it, or too late.</p>
    <p><strong>Data.</strong> 14,710 photos of 478 avocados in five stages, 0.5 GB. We start with 1,500 photos. Later we add our own from the kitchen, and cut them open to get the label.</p>
    <p><strong>Model.</strong> A pretrained ResNet-18. If it works, we leave it alone.</p>
  </div>
  <div class="count">62 words. You need at least 300.</div>
</div>
</div>
<div class="callout mt-3 text-xl">
<p><strong>No group?</strong> Come to me now. <strong>Stuck?</strong> Come to the office hours, or ask on Slack.</p>
</div>
<div class="footline">Everything is on <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page. Optional: fill in the MLOps canvas, it asks about monitoring and feedback too.</div>

<style>
.file { border: 1.5px solid var(--outline); border-radius: 6px; overflow: hidden; }
.file .bar { padding: 0.35rem 0.9rem; border-bottom: 1.5px solid var(--outline); background: var(--surface); font-family: var(--font-mono); font-size: 0.95rem; }
.file .bar svg { display: inline; vertical-align: -0.15em; }
.file .txt { padding: 0.6rem 1.1rem 0.5rem; font-size: 1.12rem; line-height: 1.33; }
.file .txt h2 { margin: 0 0 0.3rem; }
.file .txt p { margin: 0.4rem 0; }
.file .count { padding: 0.4rem 1.1rem; background: var(--accent); color: var(--on-accent); font-size: 1.1rem; font-weight: 600; }
pre code { font-size: 0.82rem !important; }
</style>

<!--
- One member is missing on DTU Learn? Hand in anyway and send me the study number.
-->

---

<h1>Sources</h1>
<div class="sources">
<p>[1] Xavier, Rodrigues &amp; Silva, <a href="https://doi.org/10.17632/3xd9n945v8.1">‘Hass’ Avocado Ripening Photographic Dataset</a>, Mendeley Data, 2024, CC BY 4.0. Photos cropped.</p>
<p>[2] Zinkevich, <a href="https://developers.google.com/machine-learning/guides/rules-of-ml">Rules of Machine Learning</a>, Google</p>
<p>[3] PAK’nSAVE New Zealand, <a href="https://www.paknsave.co.nz/more/fresh-market-update/avocado">Avocado varieties</a>: “Both Reed and Fuerte’s skin remains green, even when ripe”</p>
<p>[4] Wikimedia Commons, <a href="https://commons.wikimedia.org/wiki/File:Fuerte_(avocado_cultivar)_20230719_171045_(cropped).jpg">Fuerte (avocado cultivar)</a>, 2023, CC BY 4.0</p>
<p>[5] Buehler, Griffin &amp; Ross, <a href="https://doi.org/10.1037/0022-3514.67.3.366">Exploring the “planning fallacy”</a>, Journal of Personality and Social Psychology, 1994</p>
<p>[6] <a href="https://arxiv.org/abs/1902.09063">Medical Segmentation Decathlon</a>, 2019. Size: <a href="https://academictorrents.com/details/274be65156ed14828fb7b30b82407a2417e1924a">Academic Torrents</a></p>
<p>[7] Project MONAI, <a href="https://github.com/Project-MONAI/model-zoo">Model zoo</a></p>
<p>[8] Energinet, <a href="https://www.energidataservice.dk/tso-electricity/DayAheadPrices">Energi Data Service: Day-ahead prices</a></p>
<p>[9] Sculley et al., <a href="https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html">Hidden Technical Debt in Machine Learning Systems</a>, NeurIPS 2015</p>
</div>
