---
theme: ../theme
title: Project work
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: project
duration: 20min
layout: cover
---

# Project work

A small model in a big machine.

::figure::

<CoverScene />

---

# Congratulations, you are hired

<Contract class="mt-1" />

<!--
- You (and your group) are just hired as MLOps engineers at a start-up. In 20 minutes you start working.
-->

---
clicks: 1
---

# The start-up sells one answer: is it ripe?

<div class="text-xl mb-3">

Same avocado, five different days. **Hands up:** which one is ready for guacamole?

</div>

<EatToday :shown="$clicks > 0" />

<div v-if="$clicks > 0" class="text-xl mt-4">

**C.** And A is the same avocado, a week too late. You just labelled your first data.

</div>
<div v-else class="text-xl mt-4">

One of them is a week **too late**.

</div>

<div class="footline">[1] Xavier et al., 2024, CC BY 4.0: avocado no. 35, stored at 10 °C. Our “Mash it” is their stage 4: soft to the touch.</div>

<!--
- This is our example project for the next 15 minutes: from idea to deployed.
-->

---

# The model took one minute

<OneMinute />

<div class="grid grid-cols-[1fr_1fr_1fr_1.5fr] gap-6 mt-5 items-start">
<div class="stat"><b>1,549</b>photos to start with</div>
<div class="stat"><b>64 s</b>on a laptop, no GPU</div>
<div class="stat"><b>69%</b>of the stages right</div>
<div class="callout">

> “Keep the first model simple and get the **infrastructure** right.”

Google, Rules of ML [2]

</div>
</div>

<div class="footline">Our measurement: frozen ResNet-18 plus logistic regression, tested on avocados it has not seen. Photos: [1]. [2] Rule #4.</div>

<style>
.stat { display: flex; flex-direction: column; font-size: 1.15rem; line-height: 1.3; }
.stat b { color: var(--accent); font-size: 2.5rem; line-height: 1.15; }
.callout blockquote { margin: 0; padding: 0; border: 0; font-size: 1.2rem; }
.callout p { margin: 0; }
</style>

<!--
- It is a mediocre model, and it would happily feed you a rotten avocado. For this course it is good enough.
- 97% of the answers are at most one stage off.
-->

---

# Then the shop changes supplier

<NotRipe />

<div class="callout mt-4 text-xl">

We showed our model **ten avocados** from this basket. It would not eat a single one.

</div>

<div class="footline">[3] Fuerte “remains green, even when ripe”. Our test: ten crops of the photo, 9 × “not ripe” and 1 × “almost”. We do not know how ripe they were. Photo: [4], CC BY 4.0.</div>

<!--
- Nothing crashed. It only learned what one variety looks like.
- Ask: how would you find out? Somebody has to cut it open.
-->

---

# So the project is the loop, not the model

<div class="grid grid-cols-[13rem_1fr] gap-0 items-center">
<div class="text-xl">

Make the **second lap** boring: new photos in, new model out.

<div class="col mt-6">

**This week:** from Data to Package

</div>
<div class="col">

**Next week:** Deploy, with tests and the cloud

</div>
<div class="col">

**Week 3:** Monitor, Feedback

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

# Pick a project that feels too small

<div class="text-xl mb-4">

Thesis students guessed how many days they had left. **Your guess:** what happened?

</div>

<Thesis :shown="$clicks > 0" />

<div class="callout mt-4 text-xl" :class="{ invisible: $clicks < 1 }">

Later than their own **worst case**. Start small, and add to it when you have time.

</div>

<div class="footline">[5] Buehler, Griffin & Ross, 1994, Study 1: averages for the 33 students who finished.</div>

<!--
- Four more had still not handed in two semesters later. They are not in the average.
-->

---
clicks: 1
---

# Find your sweet spot! Which idea would you pick?

<SweetSpot :shown="$clicks > 0" />

<div v-if="$clicks > 0" class="callout mt-4 text-xl">

**D.** Now ask the four questions about your own idea.

</div>
<Discuss v-else label="With your group · 1 min" class="mt-4">

The avocado passes all four questions. **Which other idea does?**

</Discuss>

<div class="footline">[1] Avocado photos. [6] Medical Segmentation Decathlon: 7 GB. [7] MONAI model zoo. [8] Danish day-ahead prices, open data.</div>

<!--
- B can work with a subset, but you will never get feedback from a user.
- The price model will be bad. That is fine: we do not grade it.
-->

---

# An open-source framework can usually get you 80% of the way

<div class="grid grid-cols-[1.3fr_1fr] gap-8">
<HfSearch />
<div class="where text-xl">

<div class="col hl">

**Data:** [Hugging Face](https://huggingface.co/datasets), [Kaggle](https://www.kaggle.com/datasets)

</div>
<div class="col">

**Frameworks:** [PyTorch landscape](https://landscape.pytorch.org/), 134 to choose from

</div>
<div class="col">

**Ideas:** “Used by” on the GitHub page of a framework you like

</div>
<div class="callout">

**Find the original.** This copy has a third of the photos missing, and no licence.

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

# Do not wait for the data person

<TwoPlans />

<div class="mt-3 text-xl">

**One bad run:** ten photos in, any number out, on everybody’s laptop.

</div>

<!--
- Replace the bad parts later, one pull request at a time.
- Swap or review across lanes: in the end everybody should be able to explain the whole project.
-->

---

# Agree before you disagree

<div class="grid grid-cols-[minmax(0,2.5fr)_minmax(0,1fr)] gap-7 items-stretch">
<Agreement />
<div class="flex flex-col justify-between">
<div class="text-xl">

There is still only one failure mode: **group dynamics**.

Trouble? Tell me **early**, not on the 21st.

</div>
<Discuss label="After the lecture">

5 minutes. Fill it in **before** you code.

</Discuss>
</div>
</div>

<!--
- Put it in the repository. It is easier to point at a file than at a person.
-->

---

# Using agents? Pick one skill pack for the group

<div class="grid grid-cols-[1fr_1.7fr] gap-8">
<AgentLunch />
<div>
<div class="text-xl mb-4">

**No agents at all?** Fine. Otherwise, choose one of these five:

</div>
<div class="packs">

[superpowers](https://github.com/obra/superpowers) [spec-kit](https://github.com/github/spec-kit) [Pocock](https://github.com/mattpocock/skills) [Osmani](https://github.com/addyosmani/agent-skills) [pstack](https://github.com/michael-denyer/pstack-claude)

</div>
<ol class="steps text-xl mt-4">
<li><b>Commit the pack</b> and its config to the repository.</li>
<li><b>Start the agent inside your course folder.</b> Each of you hands in your own traces.</li>
<li><b>Read what it wrote</b> before you merge. You explain it, not the agent.</li>
<li><b>Write the report in your own words,</b> and say how you used AI (question 31).</li>
</ol>
</div>
</div>

<!-- todo: the skill pack rule (spec issue 682, section 6) must be on the project page before the lecture; if not, drop the pack names and step 1 -->

<div class="footline">The rules: <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page. The AGENTS.md in our template helps, but it is not a skill pack.</div>

<style>
.packs p { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0; }
.packs a { padding: 0.3rem 0.65rem; border: 2px solid var(--accent); border-radius: 6px; color: var(--ink); font-size: 1.15rem; font-weight: 600; text-decoration: none; }
</style>

<!--
- A skill pack makes the agent plan, test and review. That is the difference between agentic engineering and vibe coding.
- Made your own pack? Ask me first.
-->

---

# We look at the machine, not the model

<LookAt />

---

# Six days, and more boxes than you need

<SixDays />

<div class="callout mt-4 text-xl">

You do not need to do everything to pass. The [checklist](https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/#project-checklist) is **exhaustive**, not exhausting.

</div>

<!--
- We look at all repositories before Monday and again around the 15th, and write to you if we are worried.
- By the 22nd at midnight: code and report on main, and your own agent traces on DTU Learn.
-->

---

# Today: one repository, one link, 300 words

<div class="grid grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] gap-8">
<div>
<ol class="steps text-xl">
<li><b>Agree</b> on an idea, and on how you work.</li>
<li><b>Create a public repository</b> from the template:

```bash
uvx cookiecutter \
  https://github.com/SkafteNicki/mlops_template
```

</li>
<li><b>Write 300 words or more</b> in the README: goal, data, model.</li>
<li><b>Hand in the link</b> on DTU Learn, as a group.</li>
<li><b>Get one bad run.</b> Then go home, it is Friday.</li>
</ol>
</div>
<Readme />
</div>

<div class="callout mt-3 text-xl">

**No group?** Come to me now. **Stuck?** Come to the office hours, or ask on Slack.

</div>

<div class="footline">Everything is on <a href="https://skaftenicki.github.io/dtu_mlops/latest/pages/projects/">Projects</a> on the course page. Optional: fill in the MLOps canvas, it asks about monitoring and feedback too.</div>

<style>
pre code { font-size: 0.82rem !important; }
</style>

<!--
- One member is missing on DTU Learn? Hand in anyway and send me the study number.
-->

---

# Sources

<div class="sources">

[1] Xavier, Rodrigues & Silva, ['Hass' Avocado Ripening Photographic Dataset](https://doi.org/10.17632/3xd9n945v8.1), Mendeley Data, 2024, CC BY 4.0. Photos cropped.

[2] Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml), Google

[3] PAK’nSAVE New Zealand, [Avocado varieties](https://www.paknsave.co.nz/more/fresh-market-update/avocado): “Both Reed and Fuerte’s skin remains green, even when ripe”

[4] Wikimedia Commons, [Fuerte (avocado cultivar)](<https://commons.wikimedia.org/wiki/File:Fuerte_(avocado_cultivar)_20230719_171045_(cropped).jpg>), 2023, CC BY 4.0

[5] Buehler, Griffin & Ross, [Exploring the “planning fallacy”](https://doi.org/10.1037/0022-3514.67.3.366), Journal of Personality and Social Psychology, 1994

[6] [Medical Segmentation Decathlon](https://arxiv.org/abs/1902.09063), 2019. Size: [Academic Torrents](https://academictorrents.com/details/274be65156ed14828fb7b30b82407a2417e1924a)

[7] Project MONAI, [Model zoo](https://github.com/Project-MONAI/model-zoo)

[8] Energinet, [Energi Data Service: Day-ahead prices](https://www.energidataservice.dk/tso-electricity/DayAheadPrices)

[9] Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html), NeurIPS 2015

</div>
