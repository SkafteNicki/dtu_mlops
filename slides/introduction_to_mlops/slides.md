---
theme: ../theme
title: "MLOps: what is it?"
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: introduction_to_mlops
duration: 35min
layout: cover
---

# MLOps: what is it?

And why throwing the model over the wall is not it.

::figure::

<CoverScene />

---

# Finish this sentence

<div class="card">MLOps is <span class="blank"></span></div>

<Discuss label="On paper, alone · 1 min" class="mt-9 text-2xl!">

One sentence. "I have no idea" is a valid sentence. **Keep the paper**, you get to fix it in half an hour.

</Discuss>

<style>
.card { display: flex; align-items: flex-end; padding: 3.6rem 2.4rem 3.8rem; border: 2px solid var(--outline); border-radius: 8px; background: var(--surface); font-size: 4rem; font-weight: 600; line-height: 1; }
.blank { flex: 1; margin-left: 1.4rem; border-bottom: 5px solid var(--accent); }
</style>

<!--
- Ask two brave people to read theirs out loud. Don't correct them.
-->

---

# Thailand: 4.5 million patients, 200 specialists

<div class="mb-4 text-xl">

Diabetes can slowly make you blind. A photo of the inside of your eye shows it in time, if somebody reads the photo. The answer takes **up to 10 weeks**.

</div>

<OneSpecialist />

<div class="footline">[1] Beede et al., <i>A Human-Centered Evaluation of a Deep Learning System Deployed in Clinics</i>, CHI 2020. 4.5 million / 200 = 22,500.</div>

---

# So Google trains a model, and it beats people

<div class="mb-4 text-xl">

Take 100 photos of eyes that need a doctor. How many are found?

</div>

<FoundOrMissed />

<div class="footline">[2] Ruamviboonsuk et al., <i>npj Digital Medicine</i>, 2019: sensitivity 0.97 against 0.74, specificity 0.96 against 0.98, on 25,326 readable photos from Thailand's own screening programme.</div>

<!--
- This is a good test: real photos, from the right country, against the people who do the job today.
- Note "readable photos". It matters in two minutes.
-->

---
clicks: 4
---

# Then real life gets in the way

<Clinic :step="$clicks" />

<div class="footline">[1] Beede et al., CHI 2020: 11 clinics visited in 2018 and 2019. Model rules: too dark or blurry means no answer, and a referral.</div>

<!--
- Before the first click: collect a few guesses. After the last: "The model was fine. The room was not."
- A nurse in the study: "Some images are blurry, and I can still read it, but [the system] can't."
- The lab never saw this: unreadable photos were not in the test set.
-->

---

# Why do we focus on modelling? Because we teach people it!

<Journey class="mt-5" />

<div class="grid grid-cols-2 gap-8 mt-3 text-xl">
<div>

Courses and projects are linear in nature. The feedback is grades, or funding.

</div>
<div class="callout">

Developing AI is easy. Running AI in production is **hard**.

</div>
</div>

<div class="footline">Figure redrawn after Full Stack Deep Learning, 2022, lecture 1 [3].</div>

---

# Machine learning in the real world

<Journey loop />

<div class="footline">Figure redrawn after Full Stack Deep Learning, 2022, lecture 1 [3].</div>

<!--
- Same boxes as before, plus a user. The model only creates value in the red part.
- Back to Thailand: the paper is the line. The clinic is the red box.
-->

---

# How many AI projects make it into production?

<Quiz :columns="3" :options="['13%', '48%', '87%']" :answer="1">

<HowMany />

</Quiz>

<div v-click="1" class="mt-4 text-xl">

You will see "87% never make it" everywhere. **The most reproduced number in MLOps can't be reproduced.**

</div>

<div class="footline">[4] VentureBeat, 2019. [5] Rexer Analytics, 2023, 328 people. [6] Gartner, May 2024. [7] Shankar et al., 2022: many experiments should fail.</div>

<!--
- 100% is not the goal: most experiments should fail, but early and cheaply [7].
-->

---
clicks: 1
---

# 96 outages of an AI system. How many are pure ML?

<Outages :shown="$clicks > 0" />

<div class="footline">[8] Papasian & Underwood (Google), <i>How ML Breaks</i>, OpML 2020: about ten years of outages in one large system. Counts read off their chart.</div>

<!--
- Hands up: more than half? Less than half? The system is one of Google's.
- AI is software. So it breaks like software, and we have decades of practice with that.
-->

---

# If AI is software, maybe the solution comes from software?

<DevVersusOps />

<div class="footline">[9] Allspaw & Hammond, <i>10+ Deploys Per Day: Dev and Ops Cooperation at Flickr</i>, 2009. Both quotes are from their slides.</div>

<!--
- Dev develops what Ops can't run, Ops sets up what Dev doesn't need. In between: the wall of confusion.
-->

---

# DevOps: tear down the wall

<div class="mb-6 text-xl">

Development and operations work as one team. In 2009 Flickr releases **10+ times per day** that way. The name? "Agile System Administration Days" was too long for a hashtag.

</div>

<Equation />

<div class="footline">[9] Allspaw & Hammond, 2009. [10] Debois, on the InfoQ interview about the origin of the name, 2012.</div>

<!--
- This is the closest to a definition that I could find: mindset, processes and technologies that continuously create value.
-->

---
clicks: 1
---

# So MLOps is just DevOps with ML?

<Animals />

<div v-click="1" class="mt-3 text-2xl">

This is both a joke and not. **MLOps is directly derived from DevOps.**

</div>

---

# Why is DevOps not enough?

<div class="grid grid-cols-[1.35fr_1fr] gap-8 items-center">
<div class="devil">

Because the devil is in the ~~details~~ **data**

</div>
<Xkcd style="height: 408px" />
</div>

<div class="footline">[11] Munroe, <i>Machine Learning</i>, xkcd 1838, CC BY-NC 2.5.</div>

<style>
.devil { font-size: 2.9rem; font-weight: 600; line-height: 1.2; }
.devil :deep(strong) { color: var(--accent); }
.devil :deep(del) { color: var(--muted); }
</style>

---
clicks: 2
---

# Nobody touched the code, and it still broke

<DataFlow />

<div v-click="1" class="callout mt-6 text-xl">

Yesterday's hands: same code, same weights, but real photos instead of computer-generated ones. **89% becomes 33%.**

</div>

<div class="footline">After Breck et al., <i>The ML Test Score</i>, 2017, Fig. 1 [12].</div>

<!--
- The clinic is the same story: same model, darker photos.
- Last click: what users send today is training data tomorrow. That closes the loop.
-->

---

# Dinner for one, or a restaurant?

<Restaurant />

<div class="callout mt-5 text-xl">

**To MLOps (verb):** To harmonize the creative process of data science with the discipline of software engineering, creating a continuous, automated loop that moves models from an experimental notebook to a reliable production environment.

</div>

---

# Your turn to MLOps: fix the clinic

<OneInFive />

<div class="mt-3 text-2xl">

**21%** of the photos get no answer. To be safe, the patient is sent to a specialist.

</div>

<Discuss :min="2" class="mt-5 text-2xl!">

You may change **anything except the model**. No retraining, no bigger network. What do you do on Monday morning?

</Discuss>

<div class="footline">[1] Beede et al., CHI 2020: 393 of 1,838 photos in the first six months.</div>

<!--
- Typical answers: a lamp switch, a curtain, a second photo, a better camera, a human who reads the bad ones.
-->

---
clicks: 5
---

# What they did: one more lap

<EyeLoop :step="$clicks" />

<div class="footline">[1] Beede et al., CHI 2020. [13] Ruamviboonsuk et al., <i>Lancet Digital Health</i>, 2022. [14] Tiwari et al., <i>Nature Medicine</i>, 2026.</div>

<!--
- In the real-patient test the model finds 91% of the serious cases, the specialists 85%.
-->

---

# Ten years later: one million screenings

<Million />

<div class="footline">[15] JAMA, 2016. [13] Lancet Digital Health, 2022: 7,651 patients until March 2020. [16] Google: 200,000 (May 2023), 600,000 (October 2024). [14] Nature Medicine, September 2026: over a million.</div>

<!--
- Their own lesson after ten years: "the learning was predominantly operational in nature".
- Six years of work between the unreadable photos and the million. That work is called MLOps.
-->

---

# Chatbots need the loop too. Ask the goblins

<Goblins>

A reward for playful answers favoured goblins. Then the model's **own answers became training data**.

<div class="callout mt-4">

No test caught it. Users and employees did.

</div>

</Goblins>

<div class="footline">[17] OpenAI, <i>Where the goblins came from</i>, 29 April 2026. The quote is ours.</div>

---
clicks: 2
---

# Where's Waldo? Place the MLOps engineer

<div class="grid grid-cols-[1.9fr_1fr] gap-8 items-center">
<Roles :step="$clicks" />
<div class="text-2xl">

Who builds and runs all of this?

**Point at the screen:** where is the MLOps engineer?

<div v-click="1" class="mt-5">

Bigger circle: more talking and writing.

</div>
</div>
</div>

<div class="footline">Redrawn after Tobin, <i>ML Teams</i>, Full Stack Deep Learning, 2021 [18]. Data engineer left out.</div>

<!--
- Click 1: the other roles. Let them point once more. Click 2: Waldo.
-->

---

# What does an MLOps engineer look like?

<EngineerDesk />

<div class="flex justify-between mt-3 text-xl whitespace-nowrap">
<div>Prompt: <b>"Machine Learning operations engineer"</b></div>
<div>🔥 Buff &nbsp; 🔥 Locked in &nbsp; 🔥 Many screens</div>
</div>

---

# MLOps has been, and is, too tool centric

<Graveyard />

<div class="grid grid-cols-2 gap-8 mt-4 text-xl">
<div>

Tools die, the loop stays. So learn **what a tool is for**, not only where to click.

</div>
<div>

Picking one? Check the 4 Cs: **cost, coverage, complexity, community**.

</div>
</div>

<div class="footline">[19] pytorch/serve on GitHub, archived in August 2025. [20] Neptune, <i>Transition hub</i>, 2026. [21] lakeFS, 2025: DVC lives on as open source.</div>

---

# Summing up, MLOps at its core is...

<div class="sum">
<div><mdi-hand-coin-outline /><span>...delivering <b>value</b> for business</span></div>
<div><mdi-sync /><span>...thinking about the <b>whole</b> pipeline, not just data and model</span></div>
<div><mdi-flag-checkered /><span>...accounting for <b>long term</b> goals from the start</span></div>
</div>

<Discuss label="Take out your paper · 1 min" class="mt-7 text-2xl!">

Fix your sentence, then **read it to your neighbour** as if they had never heard the word.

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

# Today: a project that other people can work on

<div class="grid grid-cols-[1.08fr_1fr] gap-8 items-center">
<div class="text-xl">

<ol class="steps">
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/git/">Git</a></b><br>Undo your mistakes, and work with others</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/code_structure/">Code organization</a></b><br>Turn yesterday's scripts into a real project</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/good_coding_practice/">Good coding practice</a></b> <span class="small">optional</span><br>Style, types, and logs you can read later</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s2_organisation_and_version_control/cli/">Command line interfaces</a></b> <span class="small">optional</span><br>One command that anyone, or any machine, can run</li>
</ol>

</div>
<Tidy />
</div>

<div class="callout mt-5 text-xl">

Tidy up today, and the ghost of **technical debt** stays away from your project.

</div>

---

# Sources

<div class="sources two">

[1] Beede et al., _A Human-Centered Evaluation of a Deep Learning System Deployed in Clinics_, CHI 2020. [doi.org](https://doi.org/10.1145/3313831.3376718)

[2] Ruamviboonsuk et al., _Deep learning versus human graders for diabetic retinopathy_, npj Digital Medicine, 2019. [nature.com](https://www.nature.com/articles/s41746-019-0099-8)

[3] Full Stack Deep Learning, 2022, lecture 1. [fullstackdeeplearning.com](https://fullstackdeeplearning.com/course/2022/lecture-1-course-vision-and-when-to-use-ml/)

[4] VentureBeat, _Why do 87% of data science projects never make it into production?_, 2019. [venturebeat.com](https://venturebeat.com/ai/why-do-87-of-data-science-projects-never-make-it-into-production/)

[5] Rexer Analytics, _Data Science Survey_, 2023. [rexeranalytics.com](https://www.rexeranalytics.com/data-science-survey)

[6] Gartner, press release, 7 May 2024. [gartner.com](https://www.gartner.com/en/newsroom/press-releases/2024-05-07-gartner-survey-finds-generative-ai-is-now-the-most-frequently-deployed-ai-solution-in-organizations)

[7] Shankar et al., _Operationalizing Machine Learning: An Interview Study_, 2022. [PDF](https://github.com/SkafteNicki/dtu_mlops/blob/main/literature/Operationalizing_Machine_Learning_An_Interview_Study.pdf)

[8] Papasian & Underwood, _How ML Breaks_, USENIX OpML 2020. [usenix.org](https://www.usenix.org/conference/opml20/presentation/papasian)

[9] Allspaw & Hammond, _10+ Deploys Per Day_, Velocity 2009. [paulhammond.org](https://paulhammond.org/2009/06/velocity/10deploys.pdf)

[10] Debois, _InfoQ interview 2012_. [jedi.be](https://jedi.be/blog/2012/infoq-interview-2012-patrick-debois-by-manuel-pais/)

[11] Munroe, xkcd 1838, CC BY-NC 2.5. [xkcd.com](https://xkcd.com/1838/)

[12] Breck et al., _The ML Test Score_, IEEE Big Data 2017. [research.google](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)

[13] Ruamviboonsuk et al., _Real-time diabetic retinopathy screening_, Lancet Digital Health, 2022. [research.google](https://research.google/pubs/real-time-diabetic-retinopathy-screening-by-deep-learning-in-a-multisite-national-screening-programme-a-prospective-interventional-cohort-study/)

[14] Tiwari et al., _Practical lessons in the global scaling of clinical AI_, Nature Medicine, 2026. [nature.com](https://www.nature.com/articles/s41591-026-04643-9)

[15] Gulshan et al., _Deep learning for detection of diabetic retinopathy_, JAMA, 2016. [doi.org](https://doi.org/10.1001/jama.2016.17216)

[16] Google blog, [May 2023](https://blog.google/technology/health/5-myths-about-medical-ai-debunked/) and [October 2024](https://blog.google/technology/ai/arda-diabetic-retinopathy-india-thailand)

[17] OpenAI, _Where the goblins came from_, 2026. [openai.com](https://openai.com/index/where-the-goblins-came-from/)

[18] Tobin, _ML Teams_, Full Stack Deep Learning, 2021. [fullstackdeeplearning.com](https://fullstackdeeplearning.com/spring2021/lecture-13/)

[19] TorchServe. [github.com/pytorch/serve](https://github.com/pytorch/serve)

[20] Neptune, _Transition hub_. [docs.neptune.ai](https://docs.neptune.ai/transition_hub)

[21] lakeFS, _lakeFS acquires DVC_, 2025. [lakefs.io](https://lakefs.io/media-mentions/lakefs-acquires-dvc-uniting-data-version-control-pioneers/)

</div>

<style>
.two { columns: 2; column-gap: 2rem; font-size: 0.88rem; line-height: 1.3; }
.two p { break-inside: avoid; }
</style>
