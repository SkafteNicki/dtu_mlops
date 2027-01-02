---
theme: ../theme
title: Introduction to the course
subtitle: Your model works. Now what?
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: introduction_to_the_course
duration: 35min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---

<h1>Who am I?</h1>
<div class="grid grid-cols-[1.05fr_1fr] gap-10">
<div>
<h4>By day</h4>
<div class="text-xl">
<p>Bachelor, master, PhD and postdoc from DTU. Now <strong>associate professor</strong> at DTU Compute.</p>
</div>
<FromThatToThis class="mt-4" style="width: 21.5rem" />
</div>
<div v-click>
<h4>My secret identity</h4>
<div class="text-xl">
<p>Eager open-source contributor, and part-time ML engineer at <strong>Lightning AI</strong>.</p>
</div>
<SecretIdentity class="mt-2" style="width: 17.5rem; margin-inline: auto" />
<div class="logos">
<span><logos-numpy /></span>
<span><simple-icons-scikitlearn /></span>
<span><logos-pytorch-icon /></span>
<span><simple-icons-lightning /></span>
</div>
</div>
</div>
<div class="footline">Boxes: Sculley et al. [1], Fig. 1, redrawn.</div>

<style>
.logos { display: flex; gap: 1.6rem; justify-content: center; margin-top: 0.6rem; font-size: 2.6rem; }
</style>

<!--
- Old focus: inductive biases, generative models, manifold learning. New focus: MLOps, efficient machine learning.
- Open source: NumPy, scikit-learn, PyTorch; at Lightning mostly TorchMetrics and PyTorch Lightning.
-->

---

<h1>Play rock, paper, scissors with your neighbour</h1>
<PlayRound class="mt-2" />
<Discuss label="Best of three · 2 min" class="mt-5">
<p>Loser starts: say your name, what you study, and <strong>one model you have trained</strong>.</p>
</Discuss>

<!--
- Play a round with the front row first.
- They need a project group by Friday. The person next to them is a good first candidate.
-->

---

<h1>89% on the test set. And on a real hand?</h1>
<div class="text-xl mb-4">
<p>This model learned the game from <strong>computer-generated hands</strong>. Then somebody films a real one with a phone. How often is it right? <strong>Vote with your hand.</strong></p>
</div>
<TestHands />
<Quiz class="mt-3" :columns="3" :options="['89%, as measured', 'About 70%', '33%']" :answer="2">
<p><strong>The same as guessing.</strong> Nothing crashed, and no error message told anyone.</p>
</Quiz>
<div class="footline">[2] The course’s own check: a small network, 60 frames from three phone videos of one person’s hand. Images: Laurence Moroney, CC BY 2.0.</div>

<!--
- Count one, two, three, and everybody shows rock, paper or scissors.
-->

---

<h1>It says rock. Every time</h1>
<ItSaysRock :lines="['Rock.', 'Rock.', 'Rock. See? I’m learning!']" />
<div class="grid grid-cols-[1fr_2.1fr] gap-4 mt-4 text-xl">
<div><span class="num">33%</span> <span>correct</span></div>
<div><span class="num">0.997</span> <span>average confidence. On the test set it was 0.94.</span></div>
</div>
<div class="footline">[2] The course’s own check on 60 video frames: all of them were called rock.</div>

<style>
.num { color: var(--accent); font-size: 2.6rem; font-weight: 700; }
</style>

<!--
- It has never been this wrong, and never this sure.
- You will build this model today. In week 3 you point it at your own hand, and fix it.
-->

---

<h1>The model is the small red box. We do the rest</h1>
<TechDebt style="grid-template-rows: repeat(12, 1.36rem)" />
<div class="grid grid-cols-2 gap-6 mt-5">
<div>
<p><strong>The red box:</strong> how machine learning models work. That is another course.</p>
</div>
<div class="callout">
<p><strong>58.8%</strong> of Danish companies used AI in 2026 [3]. Somebody has to keep it running.</p>
</div>
</div>
<div class="footline">[1] Sculley et al., NeurIPS 2015, Fig. 1, redrawn. [3] Eurostat, December 2026: companies with 10 or more employees.</div>

---
clicks: 3
---

<h1>Three weeks, one loop</h1>
<CourseLoop :step="$clicks" />
<div class="footline">[2] The course’s own check, average of 5 runs. Same hand and background as in the photos it was retrained on, so expect less at home.</div>

<!--
- The map of the course. Tomorrow's lecture is about the loop itself.
- 33% to 93%: that is what you build towards.
-->

---

<h1>15 days: 9 with exercises, 6 for your project</h1>
<div class="cal">
<div></div>
<div class="head">Monday</div>
<div class="head">Tuesday</div>
<div class="head">Wednesday</div>
<div class="head">Thursday</div>
<div class="head">Friday</div>
<div class="wk">Week 1</div>
<div class="day today"><span class="date">4 Jan</span><span class="topic">Deep learning software</span><span class="here">you are here</span></div>
<div class="day"><span class="date">5 Jan</span><span class="topic">What is MLOps?</span></div>
<div class="day"><span class="date">6 Jan</span><span class="topic">Reproducibility</span></div>
<div class="day"><span class="date">7 Jan</span><span class="topic">Data foundations</span></div>
<div class="day project"><span class="date">8 Jan</span><span class="topic">Project</span></div>
<div class="wk">Week 2</div>
<div class="day"><span class="date">11 Jan</span><span class="topic">Continuous integration</span></div>
<div class="day"><span class="date">12 Jan</span><span class="topic">The cloud</span></div>
<div class="day"><span class="date">13 Jan</span><span class="topic">Deployment</span></div>
<div class="day project"><span class="date">14 Jan</span><span class="topic">Project</span></div>
<div class="day project"><span class="date">15 Jan</span><span class="topic">Project</span></div>
<div class="wk">Week 3</div>
<div class="day"><span class="date">18 Jan</span><span class="topic">Monitoring</span></div>
<div class="day"><span class="date">19 Jan</span><span class="topic">Scalable applications</span></div>
<div class="day project"><span class="date">20 Jan</span><span class="topic">Project</span><span class="here">summary lecture</span></div>
<div class="day project"><span class="date">21 Jan</span><span class="topic">Project</span></div>
<div class="day project"><span class="date">22 Jan</span><span class="topic">Project</span><span class="here">report due</span></div>
</div>
<div class="mt-4 text-xl">
<p>5 ECTS is <strong>140 hours</strong>, or about 9 hours for each session. The <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/timeplan/">time plan</a> has the details.</p>
</div>

<style>
.cal { display: grid; grid-template-columns: 4.6rem repeat(5, 1fr); gap: 0.5rem; }
.cal .head { color: var(--muted); font-size: 1.05rem; }
.cal .wk { align-self: center; font-weight: 600; }
.cal .day { display: flex; flex-direction: column; height: 6.35rem; padding: 0.4rem 0.7rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); line-height: 1.2; }
.cal .date, .cal .here { font-size: 0.95rem; }
.cal .topic { margin-top: 0.1rem; font-size: 1.2rem; font-weight: 600; }
.cal .here { margin-top: auto; }
.cal .project { border-color: var(--ink); background: var(--ink); color: var(--paper); }
.cal .today { border-color: var(--accent); background: var(--accent); color: var(--on-accent); }
</style>

---

<h1>A typical day</h1>
<TypicalDay />
<div class="mt-4 text-xl">
<p>Lectures are not meant to teach you anything, but to give some context. The exercises teach you.</p>
<p><strong>I am still learning how to do lectures.</strong></p>
</div>

---

<h1>Do the core modules first. Then explore</h1>
<TwoRestaurants />
<div class="grid grid-cols-3 gap-6 mt-4">
<div class="col hl">
<div class="kind"><span>M</span><h3>Core</h3></div>
<p>Do these. You need them to pass.</p>
</div>
<div class="col">
<div class="kind"><span>O</span><h3>Optional</h3></div>
<p>Not required, still recommended.</p>
</div>
<div class="col">
<div class="kind"><span>A</span><h3>Agentic</h3></div>
<p>Optional and ungraded: make an AI agent do MLOps work for you.</p>
</div>
</div>

<!-- todo: if the agentic modules are not on the course page by the lecture, drop the third column -->
<div class="footline">Exploration vs. exploitation, after a cartoon in Berkeley’s CS188 [4].</div>

<style>
.kind { display: flex; gap: 0.35rem; align-items: baseline; }
.kind span { color: var(--accent); font-size: 1.7rem; font-weight: 600; line-height: 1.15; }
.col p { margin: 0; }
</style>

<!--
- One day is one session (S), one session is several modules. The letter in front of a module tells you its kind.
- Learning by doing: we give lectures, exercises and guidance, but you decide how deep you go.
-->

---

<h1>The course in 2 statistics</h1>
<TwoStatistics />
<div class="callout mt-6">
<p>Only 64 of 442 students answered. You are welcome to discuss the selection bias over lunch.</p>
</div>
<div class="footline">[5] DTU course evaluation, 02476, January 2026, questions 1.1 and 2.1. Number of answers.</div>

---

<h1>It is not a perfect course</h1>
<div class="grid grid-cols-[1.75fr_1fr] gap-9 items-center">
<StudentChart />
<div class="text-2xl">
<p>Some would say we are on <strong>v7.0</strong> of the course; I would argue that we are on <strong>v0.0.7</strong>.</p>
<div class="callout mt-6">
<p>Found a mistake? Come talk to me. Or, from tomorrow, open a <strong>pull request</strong>.</p>
</div>
</div>
</div>
<div class="footline">[6] DTU grade statistics for 02476: registered students in January.</div>

<!--
- The first run was June 2021. This is number seven.
-->

---

<h1>The project: your idea, 3 to 5 people, 6 days</h1>
<div class="grid grid-cols-4 gap-4">
<div class="idea"><mdi-message-text /><strong>Sort tweets by topic</strong></div>
<div class="idea"><mdi-translate /><strong>Translate English to German</strong></div>
<div class="idea"><mdi-file-document-multiple /><strong>Classify scientific papers</strong></div>
<div class="idea"><mdi-rice /><strong>Tell rice types apart from photos</strong></div>
</div>
<div class="mt-4 mb-5 text-xl">
<p>Earlier projects. <strong>A bigger model is not the goal:</strong> pick a small problem and use the tools on it.</p>
</div>
<Discuss label="Same neighbour · 1 min">
<p>What would <strong>you</strong> build?</p>
</Discuss>
<div class="mt-5 text-xl">
<p>No group? Write in <code>#looking-for-group</code>, or be here on <strong>Thursday</strong> and we help. We start Friday.</p>
</div>
<div class="footline">Links to these four and the full rules: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page.</div>

<style>
.idea { display: flex; flex-direction: column; gap: 0.6rem; align-items: center; justify-content: center; height: 9.6rem; padding: 0.6rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); font-size: 1.15rem; line-height: 1.2; text-align: center; }
.idea strong { display: grid; min-height: 2.4em; place-items: center; }
.idea svg { width: 3.4rem; height: 3.4rem; }
</style>

---

<h1>How to pass</h1>
<div class="grid grid-cols-[1.25fr_1fr] gap-9">
<div>
<DreamStrip :lines="['Of course you can pass without studying…', '…in your imagination.']" />
<div class="mt-4 text-xl">
<p><strong>Do the exercises.</strong> Then show in the project that you can use the tools.</p>
</div>
</div>
<div>
<PassDots />
<div class="mt-3 text-xl">
<p><strong>1,313 of 1,321</strong> passed: 99.4%.</p>
<p>There has been one failure mode: <strong>group dynamics!</strong></p>
</div>
</div>
</div>
<div class="footline">[6] DTU grade statistics for 02476, January 2022 to January 2026, students who took the exam.</div>

<!--
- All 8 were in January 2025. DTU does not publish the reasons.
- Talk to each other early. If the group does not work, come to me before the last week.
-->

---

<h1>Three hand-ins, two dates</h1>
<div class="due">
  <svg viewBox="0 0 875 74" role="img" aria-label="Timeline from 4 to 22 January with hand-ins on 8 and 22 January">
    <path class="axis" d="M10,30 H865" />
    <g v-for="d in 19" :key="d"><path class="tick" :d="`M${12 + (d - 1) * 47},24 v12`" /></g>
    <text x="12" y="62" class="start">today</text>
    <circle cx="200" cy="30" r="13" /><text x="200" y="62" class="b">Friday 8 January</text>
    <circle cx="858" cy="30" r="13" /><text x="866" y="62" class="b end">Friday 22 January, midnight</text>
  </svg>
  <div class="cards">
    <div class="card">
      <h4>Your group · 8 January</h4>
      <div class="what"><mdi-link-variant /><span>The repository</span></div>
      <p>Hand in the link on DTU Learn.</p>
      <p>With a project description in the <code>README</code>: at least 300 words.</p>
    </div>
    <div class="card">
      <h4>Your group · 22 January</h4>
      <div class="what"><mdi-file-document-edit-outline /><span>The report</span></div>
      <p>31 questions in <code>reports/README.md</code>, on the main branch.</p>
      <p>A script collects it at midnight. It does not read Slack messages about 00:03.</p>
    </div>
    <div class="card">
      <h4>Each of you · 22 January</h4>
      <div class="what"><mdi-robot-outline /><span>Agent traces</span></div>
      <p>Did you use a coding agent in the course? Upload the zip file on DTU Learn.</p>
      <p>We give you the script that makes it.</p>
    </div>
  </div>
</div>
<div class="footline"><a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page. More about the report on Friday.</div>

<style>
.due svg { display: block; width: 100%; margin-bottom: 0.7rem; }
.due .cards svg { display: inline-block; width: 1.1em; margin: 0 0.4rem 0 0; vertical-align: -0.12em; }
.due .axis { stroke: var(--ink); stroke-width: 3px; }
.due .tick { stroke: var(--outline); stroke-width: 2px; }
.due circle { fill: var(--accent); }
.due text { fill: var(--muted); font-family: var(--font-sans); font-size: 19px; text-anchor: middle; }
.due .b { fill: var(--ink); font-weight: 600; }
.due .start { text-anchor: start; }
.due .end { text-anchor: end; }
.due .cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.due .card { min-height: 16.4rem; font-size: 1.22rem; padding: 0.9rem 1.1rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); }
.due .card .what { margin: 0.2rem 0 0.6rem; font-size: 1.5rem; font-weight: 600; }
.due .card p { line-height: 1.35; }
</style>

<!--
- The report is the whole exam: no presentation. It is graded pass or not passed.
-->

---

<h1>Can this course be vibe coded?</h1>
<blockquote>
<p>…fully give in to the vibes, embrace exponentials, and <strong>forget that the code even exists</strong>.</p>
</blockquote>
<div class="small who">Andrej Karpathy, February 2025, on “vibe coding” [7]</div>
<div v-click>
<div class="mt-5 mb-3 text-xl">
<p>You can opt out of agents completely. If your group <strong>does</strong> use them in the project:</p>
</div>
<div class="grid grid-cols-3 gap-6">
<div class="col">
<h3>1. Give it structure</h3>
<p>Use one of the approved <strong>skill packs</strong> and commit its config.</p>
</div>
<div class="col">
<h3>2. Say so</h3>
<p>The report asks how you used AI. DTU requires you to tell [8].</p>
</div>
<div class="col">
<h3>3. Show it</h3>
<p>Each of you hands in your own agent traces, not one per group.</p>
</div>
</div>
<div class="callout mt-5 text-xl">
<p>You remain fully responsible for all code. <strong>“The agent did it” is not a git author.</strong></p>
</div>
</div>

<!-- todo: the skill pack rule (A-module spec, issue 682) must be on the project page before the lecture; if not, drop column 1 -->
<div class="footline">[7] Karpathy on X, 2 February 2025. [8] DTU, study message S1906. The rules: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page.</div>

<style>
blockquote { font-size: 1.6rem !important; }
.who { padding-left: 1.4rem; font-size: 1.05rem; }
.col p { margin: 0; }
</style>

<!--
- Hands up first: who has shipped code they did not read?
- A skill pack makes the agent plan, test and review. With one we call it agentic engineering.
-->

---
clicks: 1
---

<h1>Same AI, same task. Who learned something?</h1>
<PatternBars :shown="$clicks > 0" />
<div class="grid grid-cols-2 gap-6 mt-4">
<div v-click="1" class="callout">
<p>On average, the AI group scored <strong>lower</strong> than the group without AI, and saved no significant time.</p>
</div>
<div class="text-xl">
<p>Hands up: which of the six are <strong>you</strong>?</p>
<div v-click="1"><span>Remember the I in LLM is for intelligence.</span></div>
</div>
</div>
<div class="footline">[9] Shen & Tamkin, <em>How AI Impacts Skill Formation</em>, 2026: quiz score after learning a new Python library, 52 developers, 26 with AI. Small groups, not assigned.</div>

<!--
- Average gap: 15% of the quiz points. The time difference was not significant.
- Use AI in the exercises all you want. Just be one of the top three.
-->

---

<h1>FAQ</h1>
<div class="grid grid-cols-2 gap-x-10 gap-y-10 text-xl">
<div class="col">
<h2>Can I work from home?</h2>
<p>Yes. Lectures are streamed and recorded. On project days, agree on it with your group. The links come on Slack.</p>
</div>
<div class="col">
<h2>What if I get sick?</h2>
<p>Rest first. Skip some exercises, tell your group, and still contribute to the project.</p>
</div>
<div class="col hl">
<h2>My university wants a grade</h2>
<p>Tell me <strong>this week</strong>. We can grade you on the 7-point scale, maybe with a short oral exam.</p>
</div>
<div class="col">
<h2>Is this on the exam?</h2>
<p>The exam is a report about your project. So yes: all of it, including your commit messages.</p>
</div>
</div>
<div class="mt-9 text-xl">
<p><strong>EuroTeQ student?</strong> Same course, and you get your own Slack channel.</p>
</div>
<div class="footline">More answers: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/faq/">Frequently asked questions</a> on the course page.</div>

<style>
.col h2 { margin: 0 0 0.3rem; }
.col p { margin: 0; }
</style>

---

<h1>How to get help</h1>
<div class="ladder">
  <div class="step" style="margin-left: 0"><strong>1</strong><mdi-account-multiple /><div><h3>Your neighbour</h3><p>You have already met. Explaining it is how you find the bug.</p></div></div>
  <div class="step" style="margin-left: 3.2rem"><strong>2</strong><mdi-slack /><div><h3>Slack</h3><p><code>#s1</code> for today, <code>#s2</code> tomorrow, and so on. Read <code>#general</code> every day.</p></div></div>
  <div class="step" style="margin-left: 6.4rem"><strong>3</strong><mdi-hand-wave /><div><h3>A teaching assistant</h3><p>We help all day on exercise days. Students on campus go first.</p></div></div>
  <div class="step" style="margin-left: 9.6rem"><strong>4</strong><mdi-account-tie-voice /><div><h3>Nicki</h3><p>For everything else: your group, your exam, your ideas for the course.</p></div></div>
</div>
<div class="mt-4 text-xl">
<p><strong>Help us by helping each other.</strong> Somebody in this room solved your problem ten minutes ago.</p>
<p>Rooms and hours: see #general on Slack.</p>
</div>
<div class="footline">Slack invitation: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/before/">Introduction</a> on the course page. Private things go on DTU Learn.</div>

<style>
.ladder .step { display: flex; gap: 1rem; align-items: center; width: 43rem; margin-bottom: 0.65rem; padding: 0.55rem 1.1rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); font-size: 1.12rem; line-height: 1.3; }
.ladder .step > strong { color: var(--accent); font-size: 2.2rem; line-height: 1; }
.ladder .step > svg { flex: none; width: 2.1rem; height: 2.1rem; }
.ladder .step p { margin: 0; }
.ladder .step h3 { margin: 0; font-size: 1.35rem; }
</style>

---

<h1>What I hope from this course</h1>
<div class="grid grid-cols-[1fr_1.2fr] gap-6 items-center">
<div>
<div class="word">hygge</div>
<div class="small say">[ˈhykə] noun, Danish</div>
<div class="text-xl mt-3">
<p><strong>1.</strong> a cosy time with good people</p>
<p><strong>2.</strong> the feeling when all your tests are green</p>
</div>
<div class="mt-7 text-xl">
<div><ul><li>Have fun!</li><li>Fill your toolbox with useful frameworks</li><li>(Maybe) learn something along the way</li></ul></div>
</div>
</div>
<HyggeScene />
</div>

<style>
.word { font-size: 5.6rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.25; }
.say { font-size: 1.15rem; }
</style>

---

<h1>Today: join Slack, make a folder, do session 1</h1>
<div class="grid grid-cols-[1.75fr_1fr] gap-9">
<div>
<ol class="steps text-xl">
<li><strong>Join Slack.</strong> The link is on the Introduction page.</li>
<li><div><strong>Make one folder</strong> for the whole course, and clone the material into it:</div>

```bash
mkdir 02476_mlops && cd 02476_mlops
git clone https://github.com/SkafteNicki/dtu_mlops
```

</li>
<li><strong>Do session 1,</strong> modules M1 to M4: command line, package manager, editor, deep learning software.</li>
</ol>
<div class="callout mt-3">
<p>No git yet? Download the ZIP file. Git is tomorrow.</p>
</div>
</div>
<div class="text-center">
<StartQr />
<div class="mt-3 text-xl">
<p>Start here: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/before/">Introduction</a></p>
</div>
</div>
</div>

<!--
- Next, after a short break: the lecture on deep learning software.
- Start coding agents inside this folder. The trace script only finds sessions that were started there.
-->

---

<h1>Sources</h1>
<div class="sources">
<p>[1] Sculley et al., <a href="https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html">Hidden Technical Debt in Machine Learning Systems</a>, NeurIPS 2015</p>
<p>[2] SkafteNicki/dtu_mlops, <a href="https://github.com/SkafteNicki/dtu_mlops/issues/659">Check the Rock-Paper-Scissors model on real phone photos</a>, 2026; images: <a href="https://huggingface.co/datasets/skaftenicki/rock-paper-scissors">Rock-Paper-Scissors</a>, Laurence Moroney, CC BY 2.0</p>
<p>[3] Eurostat, <a href="https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20261215-2">1 in 3 EU businesses used AI in 2026</a>, 15 December 2026</p>
<p>[4] UC Berkeley, <a href="https://inst.eecs.berkeley.edu/~cs188/sp25/assets/lectures/cs188-sp25-lec11.pdf">CS188 lecture 11</a>, spring 2025</p>
<p>[5] DTU, <a href="https://evaluering.dtu.dk/kursus/02476/355600">Course evaluation 02476, January 2026</a>: 64 of 442 students answered</p>
<p>[6] DTU, grade statistics 02476: <a href="http://karakterer.dtu.dk/Histogram/1/02476/Winter-2021">January 2022</a>, <a href="http://karakterer.dtu.dk/Histogram/1/02476/Winter-2022">2023</a>, <a href="http://karakterer.dtu.dk/Histogram/1/02476/Winter-2023">2024</a>, <a href="http://karakterer.dtu.dk/Histogram/1/02476/Winter-2024">2025</a>, <a href="http://karakterer.dtu.dk/Histogram/1/02476/Winter-2025">2026</a></p>
<p>[7] Karpathy, <a href="https://x.com/karpathy/status/1886192184808149383">post on X</a>, 2 February 2025</p>
<p>[8] DTU, <a href="https://student.dtu.dk/en/messages/studiemeddelelser/arkiv/studiemeddelelse-s1906-retningslinjer-for-brug-af-generativ-ai-i-projektrapporter-og-afsluttende-projekter?lmsgid=98eeba12-9c99-478a-aced-b0e36071efa2">Study message S1906: generative AI in project reports</a></p>
<p>[9] Shen &amp; Tamkin, <a href="https://arxiv.org/abs/2601.20245">How AI Impacts Skill Formation</a>, version 3, November 2026</p>
</div>
