---
theme: ../theme
title: "MLOps: what is it?"
subtitle: And why throwing the model over the wall is not it.
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: introduction_to_mlops
duration: 45min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---

<h1>Finish this sentence</h1>
<div class="card">MLOps is <span class="blank"></span></div>
<Discuss label="On paper, alone · 1 min" class="mt-9 text-2xl!">
<p>One sentence. “I have no idea” is a valid sentence. <strong>Keep the paper</strong>, you get to fix it in half an hour.</p>
</Discuss>

<style>
.card { display: flex; align-items: flex-end; padding: 3.6rem 2.4rem 3.8rem; border: 2px solid var(--outline); border-radius: 8px; background: var(--surface); font-size: 4rem; font-weight: 600; line-height: 1; }
.blank { flex: 1; margin-left: 1.4rem; border-bottom: 5px solid var(--accent); }
</style>

<!--
- Ask two brave people to read theirs out loud. Don't correct them.
-->

---

<h1>Thailand: 4.5 million patients, 200 specialists</h1>
<div class="mb-4 text-xl">
<p>Diabetes can slowly make you blind. A photo of the inside of your eye shows it in time, if somebody reads the photo. The answer takes <strong>up to 10 weeks</strong>.</p>
</div>
<OneSpecialist />
<div class="footline">[1] Beede et al., <em>A Human-Centered Evaluation of a Deep Learning System Deployed in Clinics</em>, CHI 2020. 4.5 million / 200 = 22,500.</div>

---

<h1>So Google trains a model, and it beats people</h1>
<div class="mb-4 text-xl">
<p>Take 100 photos of eyes that need a doctor. How many are found?</p>
</div>
<FoundOrMissed />
<div class="footline">[2] Ruamviboonsuk et al., <em>npj Digital Medicine</em>, 2019: sensitivity 0.97 against 0.74, specificity 0.96 against 0.98, on 25,326 readable photos from Thailand’s own screening programme.</div>

<!--
- This is a good test: real photos, from the right country, against the people who do the job today.
- Note "readable photos". It matters in two minutes.
-->

---
clicks: 4
---

<h1>Then real life gets in the way</h1>
<Clinic :step="$clicks" />
<div class="footline">[1] Beede et al., CHI 2020: 11 clinics visited in 2018 and 2019. Model rules: too dark or blurry means no answer, and a referral.</div>

<!--
- Before the first click: collect a few guesses. After the last: "The model was fine. The room was not."
- A nurse in the study: "Some images are blurry, and I can still read it, but [the system] can't."
- The lab never saw this: unreadable photos were not in the test set.
-->

---

<h1>Why do we focus on modelling? Because we teach people it!</h1>
<Journey class="mt-5" />
<div class="grid grid-cols-2 gap-8 mt-3 text-xl">
<div>
<p>Courses and projects are linear in nature. The feedback is grades, or funding.</p>
</div>
<div class="callout">
<p>Developing AI is easy. Running AI in production is <strong>hard</strong>.</p>
</div>
</div>
<div class="footline">Figure redrawn after Full Stack Deep Learning, 2022, lecture 1 [3].</div>

---

<h1>Machine learning in the real world</h1>
<Journey loop />
<div class="footline">Figure redrawn after Full Stack Deep Learning, 2022, lecture 1 [3].</div>

<!--
- Same boxes as before, plus a user. The model only creates value in the red part.
- Back to Thailand: the paper is the line. The clinic is the red box.
-->

---

<h1>How many AI projects make it into production?</h1>
<Quiz :columns="3" :options="['13%', '48%', '87%']" :answer="1">
<HowMany />
</Quiz>
<div v-click="1" class="mt-4 text-xl">
<p>You will see “87% never make it” everywhere. <strong>The most reproduced number in MLOps can’t be reproduced.</strong></p>
</div>
<div class="footline">[4] VentureBeat, 2019. [5] Rexer Analytics, 2023, 328 people. [6] Gartner, May 2024. [7] Shankar et al., 2022: many experiments should fail.</div>

<!--
- 100% is not the goal: most experiments should fail, but early and cheaply [7].
-->

---
clicks: 1
---

<h1>96 outages of an AI system. How many are pure ML?</h1>
<Outages :shown="$clicks > 0" />
<div class="footline">[8] Papasian & Underwood (Google), <em>How ML Breaks</em>, OpML 2020: about ten years of outages in one large system. Counts read off their chart.</div>

<!--
- Hands up: more than half? Less than half? The system is one of Google's.
- AI is software. So it breaks like software, and we have decades of practice with that.
-->

---

<h1>If AI is software, maybe the solution comes from software?</h1>
<DevVersusOps :lines="['It’s not my code, it’s your machines!', 'is paid to change things', 'It’s not my machines, it’s your code!', 'is paid to keep things stable']" />
<div class="footline">[9] Allspaw & Hammond, <em>10+ Deploys Per Day: Dev and Ops Cooperation at Flickr</em>, 2009. Both quotes are from their slides.</div>

<!--
- Dev develops what Ops can't run, Ops sets up what Dev doesn't need. In between: the wall of confusion.
-->

---

<h1>DevOps: tear down the wall</h1>
<div class="mb-6 text-xl">
<p>Development and operations work as one team. In 2009 Flickr releases <strong>10+ times per day</strong> that way. The name? “Agile System Administration Days” was too long for a hashtag.</p>
</div>
<div class="eq">
  <div><mdi-laptop /><strong>Technologies</strong><span>that support the lifecycle</span></div>
  <i>+</i>
  <div><mdi-sitemap-outline /><strong>Processes</strong><span>that keep everyone in sync</span></div>
  <i>+</i>
  <div><mdi-head-cog-outline /><strong>Mindset</strong><span>the whole lifecycle, not just your part</span></div>
  <i>=</i>
  <div class="hl"><mdi-hand-coin-outline /><strong>Value</strong><span>all the time</span></div>
</div>
<div class="footline">[9] Allspaw & Hammond, 2009. [10] Debois, on the InfoQ interview about the origin of the name, 2012.</div>

<style>
.eq { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr; gap: 0.9rem; align-items: start; }
.eq > div { display: flex; flex-direction: column; align-items: center; line-height: 1.25; text-align: center; }
.eq svg { width: 9rem; height: 9rem; }
.eq strong { margin: 0.3rem 0 0.1rem; font-size: 1.6rem; }
.eq span { color: var(--muted); font-size: 1.2rem; }
.eq i { color: var(--muted); font-size: 3.2rem; font-style: normal; line-height: 9rem; }
.eq .hl svg, .eq .hl strong { color: var(--accent); }
</style>

<!--
- This is the closest to a definition that I could find: mindset, processes and technologies that continuously create value.
-->

---
clicks: 1
---

<h1>So MLOps is just DevOps with ML?</h1>
<Animals />
<div v-click="1" class="mt-3 text-2xl">
<p>This is both a joke and not. <strong>MLOps is directly derived from DevOps.</strong></p>
</div>

---

<h1>Why is DevOps not enough?</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-8 items-center">
<div class="devil">
<p>Because the devil is in the <s>details</s> <strong>data</strong></p>
</div>
<Xkcd style="height: 408px" />
</div>
<div class="footline">[11] Munroe, <em>Machine Learning</em>, xkcd 1838, CC BY-NC 2.5.</div>

<style>
.devil { font-size: 2.9rem; font-weight: 600; line-height: 1.2; }
.devil :deep(strong) { color: var(--accent); }
.devil :deep(del) { color: var(--muted); }
</style>

---
clicks: 2
---

<h1>Nobody touched the code, and it still broke</h1>
<DataFlow />
<div v-click="1" class="callout mt-6 text-xl">
<p>Yesterday’s hands: same code, same weights, but real photos instead of computer-generated ones. <strong>89% becomes 33%.</strong></p>
</div>
<div class="footline">After Breck et al., <em>The ML Test Score</em>, 2017, Fig. 1 [12].</div>

<!--
- The clinic is the same story: same model, darker photos.
- Last click: what users send today is training data tomorrow. That closes the loop.
-->

---

<h1>Dinner for one, or a restaurant?</h1>
<Restaurant />
<div class="callout mt-5 text-xl">
<p><strong>To MLOps (verb):</strong> to turn a notebook that worked once into a service that keeps working.</p>
</div>

---

<h1>Your turn to MLOps: fix the clinic</h1>
<OneInFive />
<div class="mt-3 text-2xl">
<p><strong>21%</strong> of the photos get no answer. To be safe, the patient is sent to a specialist.</p>
</div>
<Discuss label="Turn to your neighbour" :min="2" class="mt-5 text-2xl!">
<p>You may change <strong>anything except the model</strong>. No retraining, no bigger network. What do you do on Monday morning?</p>
</Discuss>
<div class="footline">[1] Beede et al., CHI 2020: 393 of 1,838 photos in the first six months.</div>

<!--
- Typical answers: a lamp switch, a curtain, a second photo, a better camera, a human who reads the bad ones.
-->

---
clicks: 5
---

<h1>What they did: one more lap</h1>
<EyeLoop :step="$clicks" />
<div class="footline">[1] Beede et al., CHI 2020. [13] Ruamviboonsuk et al., <em>Lancet Digital Health</em>, 2022. [14] Tiwari et al., <em>Nature Medicine</em>, 2026.</div>

<!--
- In the real-patient test the model finds 91% of the serious cases, the specialists 85%.
-->

---

<h1>Ten years later: one million screenings</h1>
<Million />
<div class="footline">[15] JAMA, 2016. [13] Lancet Digital Health, 2022: 7,651 patients until March 2020. [16] Google: 200,000 (May 2023), 600,000 (October 2024). [14] Nature Medicine, September 2026: over a million.</div>

<!--
- Their own lesson after ten years: "the learning was predominantly operational in nature".
- Six years of work between the unreadable photos and the million. That work is called MLOps.
-->

---

<h1>Chatbots need the loop too. Ask the goblins</h1>
<Goblins :lines="['Think of your bug as a tiny goblin that lives in the cache.', 'ChatGPT answers in the “Nerdy” personality', 'Share of all goblins that live there']">
<p>A reward for playful answers favoured goblins. Then the model’s <strong>own answers became training data</strong>.</p>
<div class="callout mt-4">
<p>No test caught it. Users and employees did.</p>
</div>
</Goblins>
<div class="footline">[17] OpenAI, <em>Where the goblins came from</em>, 29 April 2026. The quote is ours.</div>

---
clicks: 2
---

<h1>Where’s Waldo? Place the MLOps engineer</h1>
<div class="grid grid-cols-[1.9fr_1fr] gap-8 items-center">
<Roles :step="$clicks" />
<div class="text-2xl">
<p>Who builds and runs all of this?</p>
<p><strong>Point at the screen:</strong> where is the MLOps engineer?</p>
<div v-click="1" class="mt-5">
<p>Bigger circle: more talking and writing.</p>
</div>
</div>
</div>
<div class="footline">Redrawn after Tobin, <em>ML Teams</em>, Full Stack Deep Learning, 2021 [18]. Data engineer left out.</div>

<!--
- Click 1: the other roles. Let them point once more. Click 2: Waldo.
-->

---

<h1>What does an MLOps engineer look like?</h1>
<EngineerDesk />
<div class="flex justify-between mt-3 text-xl whitespace-nowrap">
<div>Prompt: <strong>“Machine Learning operations engineer”</strong></div>
<div>🔥 Buff &nbsp; 🔥 Locked in &nbsp; 🔥 Many screens</div>
</div>

---

<h1>MLOps has been, and is, too tool centric</h1>
<Graveyard />
<div class="grid grid-cols-2 gap-8 mt-4 text-xl">
<div>
<p>Tools die, the loop stays. So learn <strong>what a tool is for</strong>, not only where to click.</p>
</div>
<div>
<p>Picking one? Check the 4 Cs: <strong>cost, coverage, complexity, community</strong>.</p>
</div>
</div>
<div class="footline">[19] pytorch/serve on GitHub, archived in August 2025. [20] Neptune, <em>Transition hub</em>, 2026. [21] lakeFS, 2025: DVC lives on as open source.</div>

---

<h1>Summing up, MLOps at its core is...</h1>
<div class="sum">
<div><mdi-hand-coin-outline /><span>...delivering <strong>value</strong> for business</span></div>
<div><mdi-sync /><span>...thinking about the <strong>whole</strong> pipeline, not just data and model</span></div>
<div><mdi-flag-checkered /><span>...accounting for <strong>long term</strong> goals from the start</span></div>
</div>
<Discuss label="Take out your paper · 1 min" class="mt-7 text-2xl!">
<p>Fix your sentence, then <strong>read it to your neighbour</strong> as if they had never heard the word.</p>
</Discuss>

<style>
.sum { display: grid; gap: 1rem; font-size: 1.75rem; line-height: 1.25; }
.sum > div { display: flex; gap: 1.4rem; align-items: center; }
.sum svg { flex: none; width: 3.6rem; height: 3.6rem; color: var(--accent); }
</style>

<!--
- Mine: "MLOps is everything you do to keep a machine learning model useful after it leaves your laptop."
-->

---

<h1>Today: a project that other people can work on</h1>
<div class="grid grid-cols-[1.08fr_1fr] gap-8 items-center">
<div class="text-xl">
<ol class="steps">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/git/">Git</a></strong></div><div>Undo your mistakes, and work with others</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/code_structure/">Code organization</a></strong></div><div>Turn yesterday’s scripts into a real project</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/good_coding_practice/">Good coding practice</a></strong> <span class="small">optional</span></div><div>Style, types, and logs you can read later</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/cli/">Command line interfaces</a></strong> <span class="small">optional</span></div><div>One command that anyone, or any machine, can run</div></li>
</ol>
</div>
<Tidy />
</div>
<div class="callout mt-5 text-xl">
<p>Tidy up today, and the ghost of <strong>technical debt</strong> stays away from your project.</p>
</div>

---

<h1>Sources</h1>
<div class="sources two">
<p>[1] Beede et al., <em>A Human-Centered Evaluation of a Deep Learning System Deployed in Clinics</em>, CHI 2020. <a href="https://doi.org/10.1145/3313831.3376718">doi.org</a></p>
<p>[2] Ruamviboonsuk et al., <em>Deep learning versus human graders for diabetic retinopathy</em>, npj Digital Medicine, 2019. <a href="https://www.nature.com/articles/s41746-019-0099-8">nature.com</a></p>
<p>[3] Full Stack Deep Learning, 2022, lecture 1. <a href="https://fullstackdeeplearning.com/course/2022/lecture-1-course-vision-and-when-to-use-ml/">fullstackdeeplearning.com</a></p>
<p>[4] VentureBeat, <em>Why do 87% of data science projects never make it into production?</em>, 2019. <a href="https://venturebeat.com/ai/why-do-87-of-data-science-projects-never-make-it-into-production/">venturebeat.com</a></p>
<p>[5] Rexer Analytics, <em>Data Science Survey</em>, 2023. <a href="https://www.rexeranalytics.com/data-science-survey">rexeranalytics.com</a></p>
<p>[6] Gartner, press release, 7 May 2024. <a href="https://www.gartner.com/en/newsroom/press-releases/2024-05-07-gartner-survey-finds-generative-ai-is-now-the-most-frequently-deployed-ai-solution-in-organizations">gartner.com</a></p>
<p>[7] Shankar et al., <em>Operationalizing Machine Learning: An Interview Study</em>, 2022. <a href="https://github.com/SkafteNicki/dtu_mlops/blob/main/literature/Operationalizing_Machine_Learning_An_Interview_Study.pdf">PDF</a></p>
<p>[8] Papasian &amp; Underwood, <em>How ML Breaks</em>, USENIX OpML 2020. <a href="https://www.usenix.org/conference/opml20/presentation/papasian">usenix.org</a></p>
<p>[9] Allspaw &amp; Hammond, <em>10+ Deploys Per Day</em>, Velocity 2009. <a href="https://paulhammond.org/2009/06/velocity/10deploys.pdf">paulhammond.org</a></p>
<p>[10] Debois, <em>InfoQ interview 2012</em>. <a href="https://jedi.be/blog/2012/infoq-interview-2012-patrick-debois-by-manuel-pais/">jedi.be</a></p>
<p>[11] Munroe, xkcd 1838, CC BY-NC 2.5. <a href="https://xkcd.com/1838/">xkcd.com</a></p>
<p>[12] Breck et al., <em>The ML Test Score</em>, IEEE Big Data 2017. <a href="https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/">research.google</a></p>
<p>[13] Ruamviboonsuk et al., <em>Real-time diabetic retinopathy screening</em>, Lancet Digital Health, 2022. <a href="https://research.google/pubs/real-time-diabetic-retinopathy-screening-by-deep-learning-in-a-multisite-national-screening-programme-a-prospective-interventional-cohort-study/">research.google</a></p>
<p>[14] Tiwari et al., <em>Practical lessons in the global scaling of clinical AI</em>, Nature Medicine, 2026. <a href="https://www.nature.com/articles/s41591-026-04643-9">nature.com</a></p>
<p>[15] Gulshan et al., <em>Deep learning for detection of diabetic retinopathy</em>, JAMA, 2016. <a href="https://doi.org/10.1001/jama.2016.17216">doi.org</a></p>
<p>[16] Google blog, <a href="https://blog.google/technology/health/5-myths-about-medical-ai-debunked/">May 2023</a> and <a href="https://blog.google/technology/ai/arda-diabetic-retinopathy-india-thailand">October 2024</a></p>
<p>[17] OpenAI, <em>Where the goblins came from</em>, 2026. <a href="https://openai.com/index/where-the-goblins-came-from/">openai.com</a></p>
<p>[18] Tobin, <em>ML Teams</em>, Full Stack Deep Learning, 2021. <a href="https://fullstackdeeplearning.com/spring2021/lecture-13/">fullstackdeeplearning.com</a></p>
<p>[19] TorchServe. <a href="https://github.com/pytorch/serve">github.com/pytorch/serve</a></p>
<p>[20] Neptune, <em>Transition hub</em>. <a href="https://docs.neptune.ai/transition_hub">docs.neptune.ai</a></p>
<p>[21] lakeFS, <em>lakeFS acquires DVC</em>, 2025. <a href="https://lakefs.io/media-mentions/lakefs-acquires-dvc-uniting-data-version-control-pioneers/">lakefs.io</a></p>
</div>

<style>
.two { columns: 2; column-gap: 2rem; font-size: 0.88rem; line-height: 1.3; }
.two p { break-inside: avoid; }
</style>
