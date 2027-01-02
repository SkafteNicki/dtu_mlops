---
theme: ../theme
title: Monitoring
subtitle: The model is online and every light is green. Can we go home?
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: monitoring
duration: 45min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---
clicks: 1
---

<h1>In these 70 seconds the model breaks. Where?</h1>
<Trace :step="$clicks" />
<div v-click="1" class="text-xl mt-1">
<p>At C, strangers began to send <strong>real photos</strong>. Nothing crashed. The answer is still <code>200 OK</code>, just wrong.</p>
</div>
<div class="footline">Our measurement: today’s API on a laptop, 1,362 requests, every value over the last 5 seconds. The few failing requests are broken files we sent on purpose. This is today’s course model, not the one from Day 1.</div>

<!--
- Everybody points at a letter first, then click. The three graphs on top are the ones most teams have.
- We only know the accuracy because we sent the photos ourselves and knew the labels. In production that line is missing.
-->

---

<h1>We are in the endgame now, and models get old</h1>
<Lemons />
<div class="callout mt-3 text-xl">
<p>Researchers let 128 combinations of model and dataset grow old. <strong>91% got worse.</strong> Nobody had touched the models.</p>
</div>
<div class="footline">Lemons: a drawing, not data. [1] Vela et al., <em>Scientific Reports</em>, 2022: four model types, 32 datasets from healthcare, transport, finance and weather.</div>

<!--
- Training takes days, the time online takes years. The course spent ten days on the yellow lemon.
-->

---
clicks: 1
---

<h1>Spring 2020: fewer patients. How many alarms?</h1>
<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-start">
<Sepsis :step="$clicks" />
<div class="text-xl">
<p>A model in 24 US hospitals warns for <strong>sepsis</strong>, a dangerous reaction to an infection.</p>
<p>Then COVID-19 comes. The hospitals now have <strong>a third fewer patients</strong>.</p>
<div v-if="$clicks === 0" class="mt-5">
<p><strong>Fewer alarms, the same, or more?</strong></p>
</div>
<div v-else class="callout mt-5">
<p><strong>Alarms per day: +43%.</strong> The University of Michigan switched the model off, after <strong>the nurses</strong> had complained. The model never did.</p>
</div>
</div>
</div>
<div class="footline"><p>[2] Wong et al., 2021; 100 = the average before.</p> <p v-if="$clicks > 0">+43%: three weeks before against after; sicker patients may explain a part. [3] Finlayson et al., 2021: switched off in April 2020.</p></div>

<!--
- Fever used to mean "maybe sepsis". In April 2020 it meant "maybe COVID". Same input, new meaning.
- The authors did not measure accuracy, only the number of alarms.
-->

---
clicks: 3
---

<h1>Four questions, and each is harder to answer</h1>
<FourLayers :step="$clicks" />
<div v-click="3" class="callout mt-4 text-xl">
<p>The three calm graphs were all from one row, Service. <strong>Machine learning breaks in the upper two.</strong></p>
</div>

<!--
- Read it from the bottom. The lower two are the same for every web shop, the upper two are why this course exists.
-->

---

<h1>Your app counts. Prometheus reads the meter</h1>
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
<p>Like the electricity meter at home: it only goes up, and somebody comes by to read it, <strong>every 15 seconds</strong>.</p>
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

<h1>Let’s set up a monitored system</h1>
<MonitoredSystem :step="$clicks" />

<!--
- This is exactly what you build today: first the left column, then the right side, then the alarm.
- Reference is the data the live model was trained on, not last week's traffic.
-->

---
clicks: 2
---

<h1>You lend out money for five years. Is the model right?</h1>
<Discuss label="Turn to your neighbour" :min="1">
<p><strong>When</strong> do you know that the model was wrong? And what do you look at <strong>until then</strong>?</p>
</Discuss>
<LabelLag class="mt-7" :step="$clicks" />
<div v-click="2" class="callout mt-5 text-xl">
<p>Until then: missed payments, <strong>who</strong> is applying, and what the model answers. None of it is the truth, but all of it is there <strong>today</strong>.</p>
</div>

<!--
- "I have no idea how well models actually perform on live data", an engineer in an interview study. Their labels came after two weeks [4].
- Default can come early, "paid back" only at the end. So the first labels are all bad news.
-->

---
clicks: 3
---

<h1>Labels for free: what can OpenAI get out of me?</h1>
<ChatSignals :step="$clicks" />
<div class="callout mt-5 text-xl">
<p>What could <strong>your</strong> app learn from people who never press a thumb?</p>
</div>
<div class="footline">A made-up chat, and our guesses. Free labels are noisy: people also copy wrong answers.</div>

---
clicks: 1
---

<h1>No labels yet? Then watch the photos</h1>
<div class="text-xl mb-3">
<p>One photo is 64 × 64 × 3 = 12,288 numbers. Start with <strong>one</strong>: how bright is it on average?</p>
</div>
<NumberLine :step="$clicks" />
<div class="footline">Mean of the red values. Each dot stands for 1/61 of the 2,370 training images or the 150 photos. Hands: Laurence Moroney, CC BY 2.0 [5]. Photos: Julien de la Bruère-Terreault, CC BY-SA 4.0 [6].</div>

<!--
- No model needed, and no labels. The drift job does this with six numbers: brightness and contrast for each colour.
-->

---
clicks: 1
---

<h1>The KS test looks for the biggest gap</h1>
<div class="grid grid-cols-[1.6fr_1fr] gap-8 items-center">
<KsGap :step="$clicks" />
<div class="text-xl">
<p>For every brightness: how many images are <strong>darker</strong>?</p>
<p>Draw the training images, draw the new ones, and measure the biggest gap.</p>
<div v-if="$clicks === 0" class="callout mt-5">
<p>A gap of 0.10 is <strong>normal luck</strong> with 150 images. We ring the bell above 0.15.</p>
</div>
<div v-else class="callout mt-5">
<p>Drift: the two do not overlap <strong>enough</strong> anymore. A gap of <strong>1.00</strong> means not at all.</p>
</div>
</div>
</div>
<div class="footline">Our measurement: 2,370 training images, 150 new images, 150 photos. KS: Kolmogorov and Smirnov. The threshold is a choice, today’s module explains ours.</div>

---
clicks: 1
---

<h1>You cannot spot the difference. The p-value can</h1>
<div class="grid grid-cols-[1.15fr_1fr] gap-9 items-center">
<Spot />
<div :class="{ invisible: $clicks < 1 }">
<table>
<thead>
<tr>
<th style="text-align:right">photos</th>
<th style="text-align:left">p &lt; 0.05?</th>
<th style="text-align:left">gap &gt; 0.15?</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align:right">300</td>
<td style="text-align:left">no, 0.09</td>
<td style="text-align:left">no, 0.07</td>
</tr>
<tr>
<td style="text-align:right">3,000</td>
<td style="text-align:left"><strong>yes</strong>, 7 × 10<sup>-15</sup></td>
<td style="text-align:left">no, 0.08</td>
</tr>
<tr>
<td style="text-align:right">30,000</td>
<td style="text-align:left"><strong>yes</strong>, 1 × 10<sup>-76</sup></td>
<td style="text-align:left">no, 0.08</td>
</tr>
</tbody>
</table>
</div>
</div>
<div v-click="1" class="callout mt-6 text-xl">
<p>The right one is <strong>1% brighter</strong>. With enough photos the p-value proves that. It never asks if anybody cares, so our bell needs <strong>both</strong>: a small p-value and a gap above 0.15.</p>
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

<h1>Drift, drift and more drift: three kinds</h1>
<div class="text-lg mb-3">
<p>A test for <strong>diabetes</strong>. Every dot is a person: <span class="dot full"></span> ill, <span class="dot"></span> healthy. The line is the rule.</p>
</div>
<ThreeDrifts />
<div class="grid grid-cols-3 gap-10 mt-3 text-lg kinds">
<div>
<h3>Other people <em>P(X)</em></h3>
<p>Trained in Copenhagen, used in rural Jutland. People are older, <strong>the rule still holds</strong>.</p>
</div>
<div>
<h3>Another mix <em>P(Y)</em></h3>
<p>Trained on everybody, used at a clinic at Rigshospitalet. <strong>Most of them are ill.</strong></p>
</div>
<div>
<h3>Another rule <em>P(Y | X)</em></h3>
<p>In 2012 Denmark got a new way to diagnose diabetes. Same people, <strong>other labels</strong>.</p>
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
.kinds h3 em {
  margin-left: 0.4rem;
  color: var(--muted);
  font-weight: 400;
}
</style>

---
clicks: 2
---

<h1>The bell rings. Is the model wrong?</h1>
<Signals :step="$clicks" />
<div class="grid grid-cols-[1.15fr_1fr] gap-7 mt-5 text-xl items-center">
<div v-click="1" class="callout">
<p>New hands: the bell rang, and the model was <strong>fine</strong>. Drift says “go and look”, it does not say “broken”.</p>
</div>
<div v-click="2">
<p>And confidence? On the hand from Day 1, that day’s model was <strong>99.7% sure</strong> and 33% right.</p>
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

<h1>It is 03:00. Do you get out of bed?</h1>
<WakeUp :step="$clicks" />
<div class="text-xl mt-4">
<p><strong>Stand up</strong> if you would. Stay down if it can wait until nine.</p>
</div>
<div class="footline">Made-up alarms. The course rule: alert on what users feel, put drift on the dashboard.</div>

<!--
- Let the standing people defend it, then click. One click per alarm.
- "0 requests" is the sneaky one: no traffic also means no errors. Fine for a new app, strange for a busy one.
- The last one: it depends on what a wrong answer costs. Decide that in daylight.
-->

---

<h1>If a robot could fix it, do not wake a human</h1>
<div class="grid grid-cols-[1fr_1.25fr] gap-8 items-center">
<div class="flex gap-2 items-end"><Robot mood="smug" arms="hips" :size="205" /><Say class="mb-20!">Disk full. Deleted the logs. 14th time this week!</Say></div>
<div>
<blockquote>
<p>“Every page response should require intelligence. If a page merely merits a robotic response, it shouldn’t be a page.”</p>
</blockquote>
<div class="small ml-5">Google’s book on running their services. A page is an alarm that wakes you.</div>
</div>
</div>
<div class="callout mt-8 text-2xl">
<p>On most nights <strong>nothing</strong> rings. Google plans for at most two incidents in a 12-hour shift.</p>
</div>
<div class="footline">[8] Beyer et al., <em>Site Reliability Engineering</em>, 2016. The robot is ours.</div>

<!--
- Too many alarms: people ignore them, and also the one that mattered. Too few: a nurse tells you, or a newspaper.
- Short on time? Skip this slide, nothing later needs it.
-->

---

<h1>At nine, somebody looks. Three possible answers</h1>
<div class="answers mt-2">
  <div>
    <div class="pic black" role="img" aria-label="A completely black photo"></div>
    <h3>1. The data is broken</h3>
    <p>The new app version sends <strong>black photos</strong>.</p>
    <div class="todo">Fix the app. Do not retrain!</div>
  </div>
  <div>
    <img class="pic" src="./images/real-rock.jpg" alt="A real fist on a green table" />
    <h3>2. The world changed</h3>
    <p>People play with <strong>real hands</strong>, on a green table.</p>
    <div class="todo hot">Label some, then retrain.</div>
  </div>
  <div>
    <img class="pic" src="./images/cgi-paper.jpg" alt="A computer-made open hand" />
    <h3>3. It is fine</h3>
    <p>New hands, but the model <strong>still gets them right</strong>.</p>
    <div class="todo">Coffee. Then adjust the bell.</div>
  </div>
</div>
<div class="footline">Check for broken data first: engineers in one interview study met it more often than a changed world [4]. Photo: Julien de la Bruère-Terreault, CC BY-SA 4.0 [6].</div>

<style>
.answers { display: grid; grid-template-columns: repeat(3, 1fr); gap: 32px; }
.answers .pic { width: 100%; height: 185px; margin-bottom: 14px; border-radius: 6px; object-fit: cover; }
.answers .black { border: 2px solid var(--outline); background: #000000; /* encoding: a black photo */ }
.answers h3 { font-size: 1.45rem !important; }
.answers p { margin: 0 !important; font-size: 1.2rem; }
.answers .todo { margin-top: 12px; padding-left: 12px; border-left: 4px solid var(--outline); font-size: 1.3rem; font-weight: 700; }
.answers .todo.hot { border-color: var(--accent); }
</style>

<!--
- Retraining on black photos gives you a model that is very good at black photos.
- To tell 2 from 3 you need labels. A few dozen are enough to start.
-->

---

<h1>To retrain you need labels. We made 24</h1>
<div class="grid grid-cols-[1.55fr_1fr] gap-7 items-center mb-4">
<Batch />
<div class="text-xl">
<p>Eight per hand, a few minutes of clicking in Label Studio.</p>
<p>We add them to our 2,520 computer-made images and train again.</p>
<p>It was right 36% of the time. <strong>And now?</strong></p>
</div>
</div>
<Quiz :columns="3" :options="['About 35%', 'About 60%', 'About 90%']" :answer="0">
<p><strong>Nothing happened.</strong> Only 1 image in 100 is a real photo, so the model learns that they do not matter.</p>
</Quiz>
<div v-if="$clicks === 0" class="footline">Our measurement, on 150 other photos of the same collection. Photos: Julien de la Bruère-Terreault, CC BY-SA 4.0 [6].</div>
<div v-else class="footline">Our measurement, mean of five runs (30% to 40%), on 150 other photos of the same collection. Photos: Julien de la Bruère-Terreault, CC BY-SA 4.0 [6].</div>

---

<h1>Same 24 photos, but give them a real share</h1>
<div class="grid grid-cols-[1.7fr_1fr] gap-7 items-center">
<RetrainChart />
<div class="text-xl">
<p>Now every <strong>batch of data</strong> gets the same share of the training. The new photos are a third of what the model sees.</p>
<p>Look at the dots: with one photo per hand you get <strong>luck</strong>, with five you get a model.</p>
<div class="callout mt-5">
<p>24 photos were enough. <strong>They only needed room.</strong></p>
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

<h1>Better on real hands, worse on the old test. Ship it?</h1>
<Gate />
<div v-click="1" class="grid grid-cols-[1.15fr_1fr] gap-7 mt-5 items-center">

```python
if candidate > live + 0.05:  # on real hands
    promote()
```

<div class="text-xl">
<p>Nobody plays with computer-made hands, so <strong>yes</strong>. Write down what “better” means <strong>before</strong> you train.</p>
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

<h1>Remember the human in the loop</h1>
<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-center">
<LoopWho :step="$clicks" />
<div class="text-xl">
<p>Today you run this loop <strong>by hand</strong> first. Then GitHub Actions runs it for you.</p>
<div v-click="1">
<p>It still stops for you before the model goes out.</p>
<div class="flex gap-1 items-end mt-4"><Robot mood="love" arms="hold" :size="140" /><Say class="mb-10!">I approve of me!</Say></div>
<div class="callout mt-3">
<p>The model never signs its <strong>own</strong> report card.</p>
</div>
</div>
</div>
</div>

<!--
- Agents can read logs and suggest a cause. Let them propose, and keep the button.
- Clicking approve without reading adds delay and no safety.
-->

---

<h1>Day 1 made you a promise</h1>
<Payoff />
<div class="callout mt-5 text-2xl">
<p>Same network. Somebody <strong>noticed</strong>, and labelled fifteen photos. One hand is easy; on many hands it went from 36% to <strong>85%</strong>.</p>
</div>
<div class="footline">Our measurement, mean of five runs. Left number: the hand from Day 1, one person, one background. Many hands: the photos on the green table.</div>

<!--
- The model was never the hard part. The loop around it is the course.
-->

---

<h1>Today: close the loop</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>
<ol class="steps text-lg">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/monitoring/">System monitoring</a></strong></div><div>Count, draw, and let your own API wake you up</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/data_drifting/">Data drifting</a></strong></div><div>Send photos of your own hand and watch the bells</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/closing_the_loop/">Closing the loop</a></strong></div><div>Label about 30, retrain, and pass your own gate</div></li>
</ol>
<div class="mt-3 text-lg">
<p>Hungry for more: <a href="https://skaftenicki.github.io/dtu_mlops/latest/s8_monitoring/deployment_testing/">Deployment testing</a>, with shadow, canary and A/B.</p>
</div>
<div class="callout mt-3 text-xl">
<p>Take the photos <strong>now</strong>, before the coffee: a dark room and an ugly table are welcome.</p>
</div>
</div>
<LifecycleLoop :highlight="['Monitor', 'Feedback', 'Data']" center="closed today" :size="370" />
</div>

<!--
- The VM costs money while it runs: stop it tonight, the modules end with how.
- Keep about ten extra photos per hand apart for the holdout set, and never train on them.
-->

---

<h1>Sources</h1>
<div class="sources">
<p>[1] Vela et al., <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC9270447/">Temporal quality degradation in AI models</a>, Scientific Reports, 2022</p>
<p>[2] Wong et al., <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC8605481/">Quantification of Sepsis Model Alerts in 24 US Hospitals Before and During the COVID-19 Pandemic</a>, JAMA Network Open, 2021</p>
<p>[3] Finlayson et al., <a href="https://doi.org/10.1056/NEJMc2104626">The Clinician and Dataset Shift in Artificial Intelligence</a>, New England Journal of Medicine, 2021</p>
<p>[4] Shankar et al., <a href="https://arxiv.org/abs/2209.09125">Operationalizing Machine Learning: An Interview Study</a>, 2022</p>
<p>[5] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the <a href="https://huggingface.co/datasets/skaftenicki/rock-paper-scissors">course mirror</a>, v1</p>
<p>[6] Julien de la Bruère-Terreault, <a href="https://github.com/DrGFreeman/rps-cv">rps-cv</a>, photos of rock, paper and scissors, CC BY-SA 4.0</p>
<p>[7] Knudsen et al., <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC8733171/">Changes in type 2 diabetes incidence and mortality associated with introduction of HbA1c as diagnostic option</a>, Lancet Regional Health Europe, 2022</p>
<p>[8] Beyer et al., Site Reliability Engineering, 2016: <a href="https://sre.google/sre-book/monitoring-distributed-systems/">Monitoring Distributed Systems</a> and <a href="https://sre.google/sre-book/being-on-call/">Being On-Call</a></p>
<p>Unnumbered measurements are ours, with the course model and the code of today’s modules, December 2026.</p>
</div>
