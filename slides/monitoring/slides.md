---
theme: ../theme
title: Monitoring
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: monitoring
duration: 35min
layout: cover
---

# Monitoring

The model is online and every light is green. Can we go home?

::figure::

<CoverScene />

---
clicks: 1
---

# In these 70 seconds the model breaks. Where?

<Trace :step="$clicks" />

<div v-click="1" class="text-xl mt-1">

At C, strangers began to send **real photos**. Nothing crashed. The answer is still `200 OK`, just wrong.

</div>

<div class="footline">Our measurement: today’s API on a laptop, 1,362 requests, every value over the last 5 seconds. The few failing requests are broken files we sent on purpose. This is today’s course model, not the one from Day 1.</div>

<!--
- Everybody points at a letter first, then click. The three graphs on top are the ones most teams have.
- We only know the accuracy because we sent the photos ourselves and knew the labels. In production that line is missing.
-->

---

# We are in the endgame now, and models get old

<Lemons />

<div class="callout mt-3 text-xl">

Researchers let 128 combinations of model and dataset grow old. **91% got worse.** Nobody had touched the models.

</div>

<div class="footline">Lemons: a drawing, not data. [1] Vela et al., <i>Scientific Reports</i>, 2022: four model types, 32 datasets from healthcare, transport, finance and weather.</div>

<!--
- Training takes days, the time online takes years. The course spent ten days on the yellow lemon.
-->

---
clicks: 1
---

# Spring 2020: fewer patients. How many alarms?

<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-start">
<Sepsis :step="$clicks" />
<div class="text-xl">

A model in 24 US hospitals warns for **sepsis**, a dangerous reaction to an infection.

Then COVID-19 comes. The hospitals now have **a third fewer patients**.

<div v-if="$clicks === 0" class="mt-5">

**Fewer alarms, the same, or more?**

</div>
<div v-else class="callout mt-5">

**Alarms per day: +43%.** The University of Michigan switched the model off, after **the nurses** had complained. The model never did.

</div>
</div>
</div>

<div class="footline">[2] Wong et al., 2021; 100 = the average before. +43%: three weeks before against after; sicker patients may explain a part. [3] Finlayson et al., 2021: switched off in April 2020.</div>

<!--
- Fever used to mean "maybe sepsis". In April 2020 it meant "maybe COVID". Same input, new meaning.
- The authors did not measure accuracy, only the number of alarms.
-->

---
clicks: 3
---

# Four questions, and each is harder to answer

<FourLayers :step="$clicks" />

<div v-click="3" class="callout mt-4 text-xl">

The three calm graphs were all from one row, Service. **Machine learning breaks in the upper two.**

</div>

<!--
- Read it from the bottom. The lower two are the same for every web shop, the upper two are why this course exists.
-->

---

# Your app counts. Prometheus reads the meter

<div class="grid grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)] gap-6">
<div>

```python
REQUESTS = Counter("predict_requests_total",
                   "Answers", ["predicted_class"])
LATENCY = Histogram("predict_latency_seconds",
                    "Time to answer")

@app.post("/predict")
def predict(file: UploadFile):
    start = time.perf_counter()
    label = model_says(file)
    REQUESTS.labels(predicted_class=label).inc()
    LATENCY.observe(time.perf_counter() - start)
    return {"class": label}
```

</div>
<div>

```text
GET /metrics

predict_requests_total
  {..="paper"}       217
  {..="rock"}        260
  {..="scissors"}    775

predict_latency_seconds
  {le="0.01"}        953
  {le="0.05"}      1,251
```

</div>
</div>

<div class="grid grid-cols-[auto_1fr] gap-6 items-center mt-5">
<div class="flex gap-5 items-center text-6xl"><simple-icons-fastapi /><mdi-arrow-left class="text-3xl text-muted" /><logos-prometheus /><mdi-arrow-left class="text-3xl text-muted" /><logos-grafana /></div>
<div class="text-xl">

Like the electricity meter at home: it only goes up, and somebody comes by to read it, **every 15 seconds**.

</div>
</div>

<div class="footline">Read near the end of our 70 seconds, and shortened. We sent about as many of each hand. The meter knew.</div>

<!--
- Today you also choose the buckets of the histogram. The default ones are too wide for a fast model.
- Look at the last number: 775 scissors. The app counted the disaster, but nobody looked.
- Grafana asks Prometheus and draws. le=0.01 means: answered within 10 milliseconds.
-->

---
clicks: 5
---

# Let’s set up a monitored system

<MonitoredSystem :step="$clicks" />

<!--
- This is exactly what you build today: first the left column, then the right side, then the alarm.
- Reference is the data the live model was trained on, not last week's traffic.
-->

---
clicks: 2
---

# You lend out money for five years. Is the model right?

<Discuss :min="1">

**When** do you know that the model was wrong? And what do you look at **until then**?

</Discuss>

<LabelLag class="mt-7" :step="$clicks" />

<div v-click="2" class="callout mt-5 text-xl">

Until then: missed payments, **who** is applying, and what the model answers. None of it is the truth, but all of it is there **today**.

</div>

<!--
- "I have no idea how well models actually perform on live data", an engineer in an interview study. Their labels came after two weeks [4].
- Default can come early, "paid back" only at the end. So the first labels are all bad news.
-->

---
clicks: 3
---

# Labels for free: what can OpenAI get out of me?

<ChatSignals :step="$clicks" />

<div class="callout mt-5 text-xl">

What could **your** app learn from people who never press a thumb?

</div>

<div class="footline">A made-up chat, and our guesses. Free labels are noisy: people also copy wrong answers.</div>

---
clicks: 1
---

# No labels yet? Then watch the photos

<div class="text-xl mb-3">

One photo is 64 × 64 × 3 = 12,288 numbers. Start with **one**: how bright is it on average?

</div>

<NumberLine :step="$clicks" />

<div class="footline">Mean of the red values. Each dot stands for 1/61 of the 2,370 training images or the 150 photos. Hands: Laurence Moroney, CC BY 2.0 [5]. Photos: Julien de la Bruère-Terreault, CC BY-SA 4.0 [6].</div>

<!--
- No model needed, and no labels. The drift job does this with six numbers: brightness and contrast for each colour.
-->

---
clicks: 1
---

# The KS test looks for the biggest gap

<div class="grid grid-cols-[1.6fr_1fr] gap-8 items-center">
<KsGap :step="$clicks" />
<div class="text-xl">

For every brightness: how many images are **darker**?

Draw the training images, draw the new ones, and measure the biggest gap.

<div v-if="$clicks === 0" class="callout mt-5">

A gap of 0.10 is **normal luck** with 150 images. We ring the bell above 0.15.

</div>
<div v-else class="callout mt-5">

Drift: the two do not overlap **enough** anymore. A gap of **1.00** means not at all.

</div>
</div>
</div>

<div class="footline">Our measurement: 2,370 training images, 150 new images, 150 photos. KS: Kolmogorov and Smirnov. The threshold is a choice, today’s module explains ours.</div>

---
clicks: 1
---

# You cannot spot the difference. The p-value can

<div class="grid grid-cols-[1.15fr_1fr] gap-9 items-center">
<Spot />
<div :class="{ invisible: $clicks < 1 }">

| photos | p < 0.05? | gap > 0.15? |
| ---: | :--- | :--- |
| 300 | no, 0.09 | no, 0.07 |
| 3,000 | **yes**, 7 × 10<sup>-15</sup> | no, 0.08 |
| 30,000 | **yes**, 1 × 10<sup>-76</sup> | no, 0.08 |

</div>
</div>

<div v-click="1" class="callout mt-6 text-xl">

The right one is **1% brighter**. With enough photos the p-value proves that. It never asks if anybody cares, so our bell needs **both**: a small p-value and a gap above 0.15.

</div>

<div class="footline">Table: made-up brightness values, one run, the exercise in today’s module Data drifting.</div>

<!--
- A busy service with only a p-value has an alarm that never stops.
- The real bell is stricter than 0.05: six tests share 1%, so p must be below 0.01 / 6.
- Six tests per run, a run every five minutes: small chances add up too.
-->

<style>
table {
  font-size: 1.25rem;
}
</style>

---

# Drift, drift and more drift: three kinds

<div class="text-lg mb-3">

A test for **diabetes**. Every dot is a person: <span class="dot full"></span> ill, <span class="dot"></span> healthy. The line is the rule.

</div>

<ThreeDrifts />

<div class="grid grid-cols-3 gap-10 mt-3 text-lg">
<div>

### Other people <span class="maths">$P(X)$</span>

Trained in Copenhagen, used in rural Jutland. People are older, **the rule still holds**.

</div>
<div>

### Another mix <span class="maths">$P(Y)$</span>

Trained on everybody, used at a clinic at Rigshospitalet. **Most of them are ill.**

</div>
<div>

### Another rule <span class="maths">$P(Y \mid X)$</span>

In 2012 Denmark got a new way to diagnose diabetes. Same people, **other labels**.

</div>
</div>

<div class="footline">A drawing, not data. New: long-term blood sugar, HbA1c. New cases per year fell by 36% until 2018 [7]. Names in the literature: covariate, label and concept drift.</div>

<!--
- A histogram of the photos can show the first two. The third is invisible without labels. That was the fever in 2020.
-->

<style>
.dot {
  display: inline-block;
  width: 0.85em;
  height: 0.85em;
  border: 2px solid var(--ink);
  border-radius: 50%;
  vertical-align: -0.08em;
}
.dot.full {
  background: var(--ink);
}
.maths {
  margin-left: 0.4rem;
  color: var(--muted);
  font-weight: 400;
}
</style>

---
clicks: 2
---

# The bell rings. Is the model wrong?

<Signals :step="$clicks" />

<div class="grid grid-cols-[1.15fr_1fr] gap-7 mt-5 text-xl items-center">
<div v-click="1" class="callout">

New hands: the bell rang, and the model was **fine**. Drift says “go and look”, it does not say “broken”.

</div>
<div v-click="2">

And confidence? On the hand from Day 1, that day’s model was **99.7% sure** and 33% right.

</div>
</div>

<div class="footline">Our measurement. PSI compares how often the model answers rock, paper and scissors; above 0.25 means act, a rule of thumb. Of 150 real photos, 141 got “scissors”.</div>

<!--
- Let them guess the last column before the first click: which rows are broken?
- No single bell is enough. Two or three that ring together are a good reason to get some labels.
-->

---
clicks: 5
---

# It is 03:00. Do you get out of bed?

<WakeUp :step="$clicks" />

<div class="text-xl mt-4">

**Stand up** if you would. Stay down if it can wait until nine.

</div>

<div class="footline">Made-up alarms. The course rule: alert on what users feel, put drift on the dashboard.</div>

<!--
- Let the standing people defend it, then click. One click per alarm.
- "0 requests" is the sneaky one: no traffic also means no errors. Fine for a new app, strange for a busy one.
- The last one: it depends on what a wrong answer costs. Decide that in daylight.
-->

---

# If a robot could fix it, do not wake a human

<div class="grid grid-cols-[1fr_1.25fr] gap-8 items-center">
<div class="flex gap-2 items-end"><Robot mood="smug" arms="hips" :size="205" /><Say class="mb-20!">Disk full. Deleted the logs. 14th time this week!</Say></div>
<div>

> “Every page response should require intelligence. If a page merely merits a robotic response, it shouldn’t be a page.”

<div class="small ml-5">Google’s book on running their services. A page is an alarm that wakes you.</div>

</div>
</div>

<div class="grid grid-cols-3 gap-7 mt-6 text-lg">
<div class="col">

### Too many

“You typically ignore most alerts.” So also the one that mattered.

</div>
<div class="col">

### Too few

A nurse tells you. Or a customer. Or a newspaper.

</div>
<div class="col hl">

### Just right

On most nights **nothing**. Google plans for at most two incidents in a 12-hour shift.

</div>
</div>

<div class="footline">[8] Beyer et al., <i>Site Reliability Engineering</i>, 2016. “You typically…”: an engineer in Shankar et al. [4]. The robot is ours.</div>

---

# At nine, somebody looks. Three possible answers

<ThreeAnswers class="mt-2" />

<div class="footline">Check for broken data first: engineers in one interview study met it more often than a changed world [4]. Photo: Julien de la Bruère-Terreault, CC BY-SA 4.0 [6].</div>

<!--
- Retraining on black photos gives you a model that is very good at black photos.
- To tell 2 from 3 you need labels. A few dozen are enough to start.
-->

---

# To retrain you need labels. We made 24

<div class="grid grid-cols-[1.55fr_1fr] gap-7 items-center mb-4">
<Batch />
<div class="text-xl">

Eight per hand, a few minutes of clicking in Label Studio.

We add them to our 2,520 computer-made images and train again.

It was right 36% of the time. **And now?**

</div>
</div>

<Quiz :columns="3" :options="['About 35%', 'About 60%', 'About 90%']" :answer="0">

**Nothing happened.** Only 1 image in 100 is a real photo, so the model learns that they do not matter.

</Quiz>

<div class="footline">Our measurement, mean of five runs (30% to 40%), on 150 other photos of the same collection. Photos: Julien de la Bruère-Terreault, CC BY-SA 4.0 [6].</div>

---

# Same 24 photos, but give them a real share

<div class="grid grid-cols-[1.7fr_1fr] gap-7 items-center">
<RetrainChart />
<div class="text-xl">

Now every **batch of data** gets the same share of the training. The new photos are a third of what the model sees.

Look at the dots: with one photo per hand you get **luck**, with five you get a model.

<div class="callout mt-5">

24 photos were enough. **They only needed room.**

</div>
</div>
</div>

<div class="footline">Our measurement: today’s model and recipe, five runs per point, the line is their mean, 150 other photos of the same green table. A new table is a new test.</div>

<!--
- This is how train_loop.py in today's exercises samples.
- Compare Day 1: there it was one person's hand, here it is many people's.
-->

---
clicks: 1
---

# Better on real hands, worse on the old test. Ship it?

<Gate />

<div v-click="1" class="grid grid-cols-[1.15fr_1fr] gap-7 mt-5 items-center">

```python
if candidate > live + 0.05:  # on real hands
    promote()
```

<div class="text-xl">

Nobody plays with computer-made hands, so **yes**. Write down what “better” means **before** you train.

</div>
</div>

<div class="footline">The run in today’s module Closing the loop. In our five runs the old test lost 3 to 20 points. Why + 0.05: you test on about 30 photos, so one photo is already 3 points.</div>

<!--
- "Any retrained model must traverse the same rigorous gated promotion pipeline as the original model."
- The 30 photos for the gate are never trained on, otherwise the gate is an exam with the answers in it.
-->

---
clicks: 1
---

# Remember the human in the loop

<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-center">
<LoopWho :step="$clicks" />
<div class="text-xl">

Today you run this loop **by hand** first. Then GitHub Actions runs it for you.

<div v-click="1">

It still stops for you before the model goes out.

<div class="flex gap-1 items-end mt-4"><Robot mood="love" arms="hold" :size="140" /><Say class="mb-10!">I approve of me!</Say></div>

<div class="callout mt-3">

The model never signs its **own** report card.

</div>
</div>
</div>
</div>

<!--
- Agents can read logs and suggest a cause. Let them propose, and keep the button.
- Clicking approve without reading adds delay and no safety.
-->

---

# Day 1 made you a promise

<Payoff />

<div class="callout mt-5 text-2xl">

Same network, same GPU. Somebody **noticed**, looked, and labelled fifteen photos.

</div>

<div class="footline">Our measurement, mean of five runs. Left number: the hand from Day 1, one person, one background. On the many hands of the green table, fifteen labels took it from 36% to 85%.</div>

<!--
- The model was never the hard part. The loop around it is the course.
-->

---

# Today: close the loop

<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>

<ol class="steps text-lg">
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/monitoring/">System monitoring</a></b><br />Count, draw, and let your own API wake you up</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/data_drifting/">Data drifting</a></b><br />Send photos of your own hand and watch the bells</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/closing_the_loop/">Closing the loop</a></b><br />Label about 30, retrain, and pass your own gate</li>
</ol>

<div class="mt-3 text-lg">

Hungry for more: <a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/deployment_testing/">Deployment testing</a>, with shadow, canary and A/B.

</div>

<div class="callout mt-3 text-xl">

Take the photos **now**, before the coffee: a dark room and an ugly table are welcome.

</div>

</div>
<LifecycleLoop :highlight="['Monitor', 'Feedback', 'Data']" center="closed today" :size="370" />
</div>

<!--
- The VM costs money while it runs: stop it tonight, the modules end with how.
- Keep about ten extra photos per hand apart for the holdout set, and never train on them.
-->

---

# Sources

<div class="sources">

[1] Vela et al., [Temporal quality degradation in AI models](https://pmc.ncbi.nlm.nih.gov/articles/PMC9270447/), Scientific Reports, 2022

[2] Wong et al., [Quantification of Sepsis Model Alerts in 24 US Hospitals Before and During the COVID-19 Pandemic](https://pmc.ncbi.nlm.nih.gov/articles/PMC8605481/), JAMA Network Open, 2021

[3] Finlayson et al., [The Clinician and Dataset Shift in Artificial Intelligence](https://doi.org/10.1056/NEJMc2104626), New England Journal of Medicine, 2021

[4] Shankar et al., [Operationalizing Machine Learning: An Interview Study](https://arxiv.org/abs/2209.09125), 2022

[5] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the [course mirror](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors), v1

[6] Julien de la Bruère-Terreault, [rps-cv](https://github.com/DrGFreeman/rps-cv), photos of rock, paper and scissors, CC BY-SA 4.0

[7] Knudsen et al., [Changes in type 2 diabetes incidence and mortality associated with introduction of HbA1c as diagnostic option](https://pmc.ncbi.nlm.nih.gov/articles/PMC8733171/), Lancet Regional Health Europe, 2022

[8] Beyer et al., Site Reliability Engineering, 2016: [Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/) and [Being On-Call](https://sre.google/sre-book/being-on-call/)

Unnumbered measurements are ours, with the course model and the code of today’s modules, December 2026.

</div>
