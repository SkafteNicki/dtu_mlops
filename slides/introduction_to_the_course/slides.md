---
theme: ../theme
title: Introduction to the course
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: introduction_to_the_course
duration: 25min
layout: cover
---

# Introduction to the course

Your model works. Now what?

::figure::

<CoverScene />

---

# Who am I?

<div class="grid grid-cols-[1.05fr_1fr] gap-10">
<div>

#### By day

<div class="text-xl">

Bachelor, master, PhD and postdoc from DTU. Now **associate professor** at DTU Compute.

</div>

<FromThatToThis class="mt-4" style="width: 21.5rem" />

</div>
<div v-click>

#### My secret identity

<div class="text-xl">

Eager open-source contributor, and part-time ML engineer at **Lightning AI**.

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

# Play rock, paper, scissors with your neighbour

<PlayRound class="mt-2" />

<Discuss label="Best of three · 2 min" class="mt-5">

Loser starts: say your name, what you study, and **one model you have trained**.

</Discuss>

<!--
- Play a round with the front row first.
- They need a project group by Friday. The person next to them is a good first candidate.
-->

---

# 89% on the test set. And on a real hand?

<div class="text-xl mb-4">

This model learned the game from **computer-generated hands**. Then somebody films a real one with a phone. How often is it right? **Vote with your hand.**

</div>

<TestHands />

<Quiz class="mt-3" :columns="3" :options="['89%, as measured', 'About 70%', '33%']" :answer="2">

**The same as guessing.** Nothing crashed, and no error message told anyone.

</Quiz>

<div class="footline">[2] The course's own check: a small network, 60 frames from three phone videos of one person's hand. Images: Laurence Moroney, CC BY 2.0.</div>

<!--
- Count one, two, three, and everybody shows rock, paper or scissors.
-->

---

# It says rock. Every time

<ItSaysRock />

<div class="grid grid-cols-[1fr_2.1fr] gap-4 mt-4 text-xl">
<div><b class="num">33%</b> correct</div>
<div><b class="num">0.997</b> average confidence. On the test set it was 0.94.</div>
</div>

<div class="footline">[2] The course's own check on 60 video frames: all of them were called rock.</div>

<style>
.num { color: var(--accent); font-size: 2.6rem; }
</style>

<!--
- It has never been this wrong, and never this sure.
- You will build this model today. In week 3 you point it at your own hand, and fix it.
-->

---

# The model is the small red box. We do the rest

<TechDebt style="grid-template-rows: repeat(12, 1.36rem)" />

<div class="grid grid-cols-2 gap-6 mt-5">
<div>

**The red box:** how machine learning models work. That is another course.

</div>
<div class="callout">

**58.8%** of Danish companies used AI in 2026 [3]. Somebody has to keep it running.

</div>
</div>

<div class="footline">[1] Sculley et al., NeurIPS 2015, Fig. 1, redrawn. [3] Eurostat, December 2026: companies with 10 or more employees.</div>

---
clicks: 3
---

# Three weeks, one loop

<CourseLoop :step="$clicks" />

<div class="footline">[2] The course's own check, average of 5 runs. Same hand and background as in the photos it was retrained on, so expect less at home.</div>

<!--
- The map of the course. Tomorrow's lecture is about the loop itself.
- 33% to 93%: that is what you build towards.
-->

---

# 15 days: 9 with exercises, 6 for your project

<CourseCalendar />

<div class="mt-4 text-xl">

5 ECTS is **140 hours**, or about 9 hours for each session. The [time plan](https://skaftenicki.github.io/dtu_mlops/latest/pages/timeplan/) has the details.

</div>

---

# A typical day

<TypicalDay />

<div class="mt-4 text-xl">

Lectures are not meant to teach you anything, but to give some context. The exercises teach you.

**I am still learning how to do lectures.**

</div>

---

# Do the core modules first. Then explore

<TwoRestaurants />

<div class="grid grid-cols-3 gap-6 mt-4">
<div class="col hl">

### <span class="kind">M</span> Core

Do these. You need them to pass.

</div>
<div class="col">

### <span class="kind">O</span> Optional

Not required, still recommended.

</div>
<div class="col">

### <span class="kind">A</span> Agentic

Optional and ungraded: make an AI agent do MLOps work for you.

</div>
</div>

<!-- todo: if the agentic modules are not on the course page by the lecture, drop the third column -->

<div class="footline">Exploration vs. exploitation, after a cartoon in Berkeley's CS188 [4].</div>

<style>
.kind { color: var(--accent); font-size: 1.7rem; }
.col p { margin: 0; }
</style>

<!--
- One day is one session (S), one session is several modules. The letter in front of a module tells you its kind.
- Learning by doing: we give lectures, exercises and guidance, but you decide how deep you go.
-->

---

# The course in 2 statistics

<TwoStatistics />

<div class="callout mt-6">

Only 64 of 442 students answered. You are welcome to discuss the selection bias over lunch.

</div>

<div class="footline">[5] DTU course evaluation, 02476, January 2026, questions 1.1 and 2.1. Number of answers.</div>

---

# It is not a perfect course

<div class="grid grid-cols-[1.75fr_1fr] gap-9 items-center">
<StudentChart />
<div class="text-2xl">

Some would say we are on **v7.0** of the course; I would argue that we are on **v0.0.7**.

<div class="callout mt-6">

Found a mistake? Come talk to me. Or, from tomorrow, open a **pull request**.

</div>

</div>
</div>

<div class="footline">[6] DTU grade statistics for 02476: registered students in January.</div>

<!--
- The first run was June 2021. This is number seven.
-->

---

# The project: your idea, 3 to 5 people, 6 days

<div class="grid grid-cols-4 gap-4">
<div class="idea"><mdi-message-text /><b>Sort tweets by topic</b></div>
<div class="idea"><mdi-translate /><b>Translate English to German</b></div>
<div class="idea"><mdi-file-document-multiple /><b>Classify scientific papers</b></div>
<div class="idea"><mdi-rice /><b>Tell rice types apart from photos</b></div>
</div>

<div class="mt-4 mb-5 text-xl">

Earlier projects. **A bigger model is not the goal:** pick a small problem and use the tools on it.

</div>

<Discuss label="Same neighbour · 1 min">

What would **you** build?

</Discuss>

<div class="mt-5 text-xl">

No group? Write in `#looking-for-group`, or be here on **Thursday** and we help. We start Friday.

</div>

<div class="footline">Links to these four and the full rules: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page.</div>

<style>
.idea { display: flex; flex-direction: column; gap: 0.6rem; align-items: center; justify-content: center; height: 9.6rem; padding: 0.6rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); font-size: 1.15rem; line-height: 1.2; text-align: center; }
.idea b { display: grid; min-height: 2.4em; place-items: center; }
.idea svg { width: 3.4rem; height: 3.4rem; }
</style>

---

# How to pass

<div class="grid grid-cols-[1.25fr_1fr] gap-9">
<div>
<DreamStrip />
<div class="mt-4 text-xl">

**Do the exercises.** Then show in the project that you can use the tools.

</div>
</div>
<div>
<PassDots />
<div class="mt-3 text-xl">

**1,313 of 1,321** passed: 99.4%.

There has been one failure mode: **group dynamics!**

</div>
</div>
</div>

<div class="footline">[6] DTU grade statistics for 02476, January 2022 to January 2026, students who took the exam.</div>

<!--
- All 8 were in January 2025. DTU does not publish the reasons.
- Talk to each other early. If the group does not work, come to me before the last week.
-->

---

# Three hand-ins, two dates

<HandIns />

<div class="footline"><a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page. More about the report on Friday.</div>

<!--
- The report is the whole exam: no presentation. It is graded pass or not passed.
-->

---

# Can this course be vibe coded?

> …fully give in to the vibes, embrace exponentials, and **forget that the code even exists**.

<div class="small who">Andrej Karpathy, February 2025, on “vibe coding” [7]</div>

<div v-click>

<div class="mt-5 mb-3 text-xl">

You can opt out of agents completely. If your group **does** use them in the project:

</div>

<div class="grid grid-cols-3 gap-6">
<div class="col">

### 1. Give it structure

Use one of the approved **skill packs** and commit its config.

</div>
<div class="col">

### 2. Say so

The report asks how you used AI. DTU requires you to tell [8].

</div>
<div class="col">

### 3. Show it

Each of you hands in your own agent traces, not one per group.

</div>
</div>

<div class="callout mt-5 text-xl">

You remain fully responsible for all code. **“The agent did it” is not a git author.**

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

# Same AI, same task. Who learned something?

<PatternBars :shown="$clicks > 0" />

<div class="grid grid-cols-2 gap-6 mt-4">
<div v-click="1" class="callout">

On average, the AI group scored **lower** than the group without AI, and saved no significant time.

</div>
<div class="text-xl">

Hands up: which of the six are **you**?

<div v-click="1">Remember the I in LLM is for intelligence.</div>

</div>
</div>

<div class="footline">[9] Shen & Tamkin, <i>How AI Impacts Skill Formation</i>, 2026: quiz score after learning a new Python library, 52 developers, 26 with AI. Small groups, not assigned.</div>

<!--
- Average gap: 15% of the quiz points. The time difference was not significant.
- Use AI in the exercises all you want. Just be one of the top three.
-->

---

# FAQ

<div class="grid grid-cols-2 gap-x-10 gap-y-10 text-xl">
<div class="col">

## Can I work from home?

Yes. Lectures are streamed and recorded. On project days, agree on it with your group. <Stream />

</div>
<div class="col">

## What if I get sick?

Work from home if you can. If not, skip some exercises, but still contribute to the project.

</div>
<div class="col hl">

## My university wants a grade

Tell me **this week**. We can grade you on the 7-point scale, maybe with a short oral exam.

</div>
<div class="col">

## Is this on the exam?

The exam is a report about your project. So yes: all of it, including your commit messages.

</div>
</div>

<div class="mt-9 text-xl">

**EuroTeQ student?** Same course, and you get your own Slack channel.

</div>

<div class="footline">More answers: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/faq/">Frequently asked questions</a> on the course page.</div>

<style>
.col h2 { margin: 0 0 0.3rem; }
.col p { margin: 0; }
</style>

---

# How to get help

<HelpLadder />

<div class="mt-4 text-xl">

**Help us by helping each others.** Somebody in this room solved your problem ten minutes ago.

<Rooms />

</div>

<div class="footline">Slack invitation: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/before/">Introduction</a> on the course page. Private things go on DTU Learn.</div>

---

# What I hope from this course

<div class="grid grid-cols-[1fr_1.2fr] gap-6 items-center">
<div>

<div class="word">hygge</div>
<div class="small say">[ˈhykə] noun, Danish</div>

<div class="text-xl mt-3">

**1.** a cosy time with good people

**2.** the feeling when all your tests are green

</div>

<div class="mt-7 text-xl">

- Have fun!
- Fill your toolbox with useful frameworks
- (Maybe) learn something along the way

</div>

</div>
<HyggeScene />
</div>

<style>
.word { font-size: 5.6rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.25; }
.say { font-size: 1.15rem; }
</style>

---

# Today: join Slack, make a folder, do session 1

<div class="grid grid-cols-[1.75fr_1fr] gap-9">
<div>

<ol class="steps text-xl">
<li><b>Join Slack.</b> The link is on the Introduction page.</li>
<li><b>Make one folder</b> for the whole course, and clone the material into it:

```bash
mkdir 02476_mlops && cd 02476_mlops
git clone https://github.com/SkafteNicki/dtu_mlops
```

</li>
<li><b>Do session 1,</b> modules M1 to M4: command line, package manager, editor, deep learning software.</li>
</ol>

<div class="callout mt-3">

No git yet? Download the ZIP file. Git is tomorrow.

</div>

</div>
<div class="text-center">
<StartQr />
<div class="mt-3 text-xl">

Start here: [Introduction](https://skaftenicki.github.io/dtu_mlops/latest/pages/before/)

</div>
</div>
</div>

<!--
- Next, after a short break: the lecture on deep learning software.
- Start coding agents inside this folder. The trace script only finds sessions that were started there.
-->

---

# Sources

<div class="sources">

[1] Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html), NeurIPS 2015

[2] SkafteNicki/dtu_mlops, [Check the Rock-Paper-Scissors model on real phone photos](https://github.com/SkafteNicki/dtu_mlops/issues/659), 2026; images: [Rock-Paper-Scissors](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors), Laurence Moroney, CC BY 2.0

[3] Eurostat, [1 in 3 EU businesses used AI in 2026](https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20261215-2), 15 December 2026

[4] UC Berkeley, [CS188 lecture 11](https://inst.eecs.berkeley.edu/~cs188/sp25/assets/lectures/cs188-sp25-lec11.pdf), spring 2025

[5] DTU, [Course evaluation 02476, January 2026](https://evaluering.dtu.dk/kursus/02476/355600): 64 of 442 students answered

[6] DTU, grade statistics 02476: [January 2022](http://karakterer.dtu.dk/Histogram/1/02476/Winter-2021), [2023](http://karakterer.dtu.dk/Histogram/1/02476/Winter-2022), [2024](http://karakterer.dtu.dk/Histogram/1/02476/Winter-2023), [2025](http://karakterer.dtu.dk/Histogram/1/02476/Winter-2024), [2026](http://karakterer.dtu.dk/Histogram/1/02476/Winter-2025)

[7] Karpathy, [post on X](https://x.com/karpathy/status/1886192184808149383), 2 February 2025

[8] DTU, [Study message S1906: generative AI in project reports](https://student.dtu.dk/en/messages/studiemeddelelser/arkiv/studiemeddelelse-s1906-retningslinjer-for-brug-af-generativ-ai-i-projektrapporter-og-afsluttende-projekter?lmsgid=98eeba12-9c99-478a-aced-b0e36071efa2)

[9] Shen & Tamkin, [How AI Impacts Skill Formation](https://arxiv.org/abs/2601.20245), version 3, November 2026

</div>
