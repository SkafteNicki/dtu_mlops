---
theme: ../theme
title: Data foundations
subtitle: Your starting point should always be the data in ML!
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: data_foundations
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

<h1>October 2020: what happened this weekend?</h1>
<div class="text-xl">
<p v-if="$clicks === 0">New COVID-19 cases in the UK, per day. <strong>Hands up:</strong> does the weekend go up, down, or stay flat?</p>
<p v-else>New COVID-19 cases in the UK, per day. <strong>The virus did not triple.</strong> Somebody found the missing ones.</p>
</div>
<CasesChart :shown="$clicks > 0" class="mt-3" />
<div class="footline">[1] Johns Hopkins CSSE, daily reports for 28 September to 4 October 2020: day-to-day difference of the UK total.</div>

<!--
- Click after the vote. Then ask what could make the numbers jump like this.
-->

---

<h1>The spreadsheet was full</h1>
<div class="grid grid-cols-[1fr_1.25fr] gap-9 items-center">
<div class="text-xl">
<p>The labs sent text files. A script copied them into Excel, in the <strong>old <code>.xls</code> format from 1987</strong>.</p>
<p>It holds 65,536 rows. One test took several, so a sheet was full after about <strong>1,400 people</strong>.</p>
<div class="callout mt-5 text-2xl">
<p>“Further cases were <strong>simply left off</strong>.”</p>
</div>
<div class="mt-5">
<p>It took a week before anybody noticed.</p>
</div>
</div>
<FullSheet />
</div>
<div class="footline">[2] BBC News, 5 October 2020 (quote and format). [3] Public Health England, 4 October 2020: 25 September to 2 October. Drawing is ours.</div>

<!--
- .xlsx replaced .xls in 2007 and holds 16 times as many rows.
- Everybody did get their own test result. The list for contact tracing was the one that was cut.
-->

---

<h1>What a full spreadsheet costs</h1>
<PriceDots class="mt-2" />
<div class="callout mt-4 text-xl">
<p>The code did its job and gave no error message. <strong>The data was wrong.</strong></p>
</div>
<div class="footline">One dot is 100 people. [3] Public Health England, 2020. [4] Fetzer & Graeber, 2020: their most careful estimate. They warn against taking the exact size at face value.</div>

<!--
- The two economists compared areas that lost many cases with areas that, by chance, lost few.
- The estimate is one study. The 15,841 is official.
-->

---
clicks: 1
---

<h1>Same mistake, our model. Which run is broken?</h1>
<div class="text-xl mb-3">
<p>We trained twice. For one run, the label file was <strong>cut off after row 1,500</strong>. Vote: A or B?</p>
</div>
<TwoRuns :shown="$clicks > 0" />
<div class="footline">Our measurement: the model from day 1, 10 epochs. Images: Laurence Moroney, CC BY 2.0 [5].</div>

<!--
- The hint: A starts at 1.10 = ln 3, B at 0.77, close to ln 2. B only ever saw two classes.
- Three seeds: the cut run has the lower loss in all three.
-->

---

<h1>It has never heard of scissors</h1>
<div class="scene">
  <img src="./images/hand-scissors.jpg" alt="Computer-generated hand showing scissors" />
  <div class="talk">
    <Say>That is a rock.</Say>
    <Robot mood="smug" arms="point" flip :size="210" />
  </div>
  <div class="talk">
    <Say tail="right">With two twigs on it.</Say>
    <Robot mood="happy" arms="shrug" :size="210" />
  </div>
  <div class="count">
    <div><strong>0</strong> of 124</div>
    <span>scissors found in the test set</span>
    <div class="row"><i style="width: 67.7%">84 “rock”</i><i class="p" style="width: 32.3%">40 “paper”</i></div>
  </div>
</div>
<div class="callout mt-5 text-2xl">
<p>Bad code crashes. <strong>Bad data trains</strong>, and the loss looks great.</p>
</div>
<div class="footline">Our measurement, run B on the 372 images of the test set. The file is sorted by name: paper, rock, scissors. Scissors begin at row 1,581. Images: [5].</div>

<style>
.scene { display: grid; grid-template-columns: 13.5rem 1fr 1fr 16.5rem; gap: 0.8rem; align-items: end; height: 18.6rem; }
.scene img { width: 100%; border-radius: 6px; }
.scene .talk { display: flex; flex-direction: column; align-items: center; }
.scene .talk :deep(.say) { white-space: nowrap; }
.scene .count { align-self: center; font-size: 1.25rem; line-height: 1.35; }
.scene .count div:first-child { font-size: 2rem; font-weight: 600; }
.scene .count strong { color: var(--accent); font-size: 5rem; line-height: 1; }
.scene .row { display: flex; margin-top: 0.9rem; }
.scene .row i { padding: 0.4rem 0 0.4rem 0.45rem; background: var(--accent); color: var(--on-accent); font-size: 1rem; font-style: normal; font-weight: 600; white-space: nowrap; }
.scene .row .p { background: var(--ink); color: var(--paper); }
</style>

<!--
- The same in all three seeds: 0 of 124 scissors.
-->

---
class: quote
---

<blockquote>
<p>Everyone wants to do the <strong>model work</strong>,<br data-visual-line-break>not the data work.</p>
</blockquote>
<p class="author">An AI practitioner. Of the 53 people in the study, 92% had seen bad data come back to bite them later [6]</p>
<div class="footline">[6] Sambasivan et al., <em>Data Cascades in High-Stakes AI</em>, CHI 2021.</div>

---

<h1>Today we build the part that would have noticed</h1>
<FourJobs />

<!--
- The map of the lecture and of the exercises: from the top, then left to right.
-->

---
clicks: 1
---

<h1>A teammate “fixes” three images in your data folder</h1>
<div class="grid grid-cols-[1.25fr_1fr] gap-8 items-center">

```text
data/
  rock01-000.png    4 Jan 09:12
  rock01-001.png    6 Jan 16:55   # fixed :)
  rock01-002.png    4 Jan 09:12
  rock01-003.png    6 Jan 16:56   # fixed :)
  rock01-004.png    6 Jan 16:58   # fixed :)
  ...
```

<Discuss label="Turn to your neighbour" :min="2">
<p>Nothing crashes. <strong>What is broken now?</strong> Find three things.</p>
</Discuss>
</div>
<div v-click="1" class="grid grid-cols-3 gap-6 mt-7 text-xl">
<div class="col hl">
<h3>Monday’s model</h3>
<p>The data it learned from no longer exists.</p>
</div>
<div class="col">
<h3>Your copy</h3>
<p>Same file names as theirs, other images.</p>
</div>
<div class="col">
<h3>The reason</h3>
<p>What was wrong? Only your teammate knows.</p>
</div>
</div>

<style>
pre.shiki { font-size: 1.02rem !important; }
.col h3 { font-size: 1.5rem; }
</style>

---

<h1>Bronze, silver, gold: three folders and one rule</h1>
<DataLayers />
<div class="footline">Names from the lakehouse world [7]. You may know them as raw, interim and processed. Images: [5].</div>

<!--
- The rule is under bronze: only add, never edit. New images are a new batch folder.
-->

---

<h1>Version the pipeline, not the data</h1>
<KeepTwo />
<div class="grid grid-cols-[1.1fr_1fr] gap-8 mt-6">
<div>

```bash
rm -rf data/silver data/gold
```

<div class="mt-3 text-xl">
<p>Would you dare to run this on a Friday? <strong>If you sweat, something is not in bronze or in git.</strong></p>
</div>
</div>
<div class="callout text-xl">
<p><strong>When not to:</strong> the build takes days, or gives new bytes each time. Then save a snapshot of the output too. DVC and lakeFS do that.</p>
</div>
</div>

<!--
- "Same bytes" is the price: no timestamps, no unsorted file lists, pinned versions. Yesterday's lecture.
-->

---

<h1>Seed 42, 150 new images. How many old ones move?</h1>

```python
n = len(images)   # 2,370, and then 2,520
order = np.random.default_rng(42).permutation(n)
train, val, test = np.split(order, [int(0.8 * n), int(0.9 * n)])
```

<Quiz class="mt-5" :columns="3" :options="['None, I set a seed', '6', '208']" :answer="2">
<p><strong>208 change split.</strong> Six go from test to train: the model now studies its own exam questions. A seed fixes the shuffle, <strong>not the list you shuffle</strong>.</p>
</Quiz>
<div class="footline">Our measurement on today’s two batches: 2,370 images, then 2,520.</div>

---

<h1>Let the image decide</h1>
<div class="text-xl mb-4">
<p>Hash the file, read the hash as a number, keep the last two digits. Add a million images, and <strong>these four don’t move</strong>.</p>
</div>
<HashLine />
<div class="footline">Real files, real hashes: int(sha256, 16) % 100. Images that change split when the 150 arrive: 0. Images: [5].</div>

---
clicks: 1
---

<h1>Which data made this model?</h1>
<Lineage :forward="$clicks > 0" class="mt-2" />
<div class="mt-5 text-xl">
<div v-if="$clicks === 0">
<p><strong>Read it backwards:</strong> model, gold, silver, bronze, and the commit that built each step.</p>
</div>
<div v-else>
<p><strong>Now read it forwards.</strong> In week 3 the images are photos of real people. One of them wants theirs deleted, and in the EU that is often their right [8].</p>
<div class="callout mt-3">
<p>The one exception to “never touch bronze”. The graph shows where to look.</p>
</div>
</div>
</div>
<div class="footline"><p>Names as in today’s exercises. The commit is made up.</p> <p v-if="$clicks > 0">[8] GDPR, Article 17. Old versions of a layer count as copies too.</p></div>

<!--
- Yesterday W&B tracked your runs. Today it also keeps a copy of silver and gold for training.
- Lose the copy, and you build it again.
-->

---
clicks: 1
---

<h1>Label these four. No talking</h1>
<Doodles :shown="$clicks > 0" class="mt-1" />
<Discuss v-if="$clicks === 0" :min="1" label="On paper, alone, then compare" class="mt-4">
<p><strong>One word per drawing.</strong> How many do you and your neighbour agree on?</p>
</Discuss>
<div v-else class="callout mt-4 text-xl">
<p>People got a word and 20 seconds to draw it. The word became the label. <strong>Is the label wrong, or the drawing?</strong></p>
</div>
<div class="footline">Real drawings from <em>Quick, Draw!</em>, Google, CC BY 4.0 [9]: 50 million drawings, about 1 in 10 with a wrong label [10].</div>

<!--
- Let a few people shout their words before the click.
- Drawing 4 is the good fight: it does say "dog", in a way.
-->

---

<h1>Ten famous test sets, all with wrong labels</h1>
<div class="grid grid-cols-[1.45fr_1fr] gap-8 items-center">
<LabelErrors />
<div class="text-xl">
<div class="big">2,916</div>
<p>wrong labels among the 50,000 test images of ImageNet. We rank models by tenths of a percent on it.</p>
<div class="callout mt-6">
<p>Look at your data. <strong>Also when you think you know it.</strong></p>
</div>
</div>
</div>
<div class="footline">[10] Northcutt et al., NeurIPS 2021, Table 1: share of labels that people rejected. A lower bound; the authors suspect more.</div>

<!--
- Short on time? Skip this slide, nothing later needs it.
-->

---
clicks: 1
---

<h1>At which image does it stop being a rock?</h1>
<div class="text-xl mb-3">
<p>Your model will copy your answer. <strong>Show the number with your fingers.</strong></p>
</div>
<ThumbSeries :shown="$clicks > 0" />
<div v-if="$clicks > 0" class="grid grid-cols-[1fr_1.15fr] gap-8 mt-3 items-center">
<div class="text-xl">
<p>The dataset never doubts. So <strong>write the rule down first</strong>, then label 150 images.</p>
</div>

```text
image,label,annotator,labeled_at
bronze/images/batch-001/img-017.png,rock,
  you@dtu.dk,2027-01-07T11:02:00Z
```

</div>
<div class="footline">Five frames of one hand in our training set. Images: [5].</div>

<!--
- No wrong answers. The point is that the room disagrees, and the label file can't tell you that.
- Labels are data: save who said it and when, and never overwrite the file.
-->

---
clicks: 1
---

<h1>Eight rows, four problems. Find them</h1>
<FindErrors :shown="$clicks > 0">
<Discuss label="Turn to your neighbour" :min="2">
<p>Which rows would you <strong>not</strong> train on? And which problem did your neighbour miss?</p>
</Discuss>
</FindErrors>
<div class="footline">A silver table with a broken batch in it, paths and hashes shortened. You get one like it today. Images: [5].</div>

---

<h1>Write down what you just found</h1>
<div class="grid grid-cols-[auto_1fr] gap-5">
<div>

```python
import pandas as pd
import pandera.pandas as pa

class Silver(pa.DataFrameModel):
    path: str = pa.Field(unique=True)
    sha256: str = pa.Field(unique=True)
    label: str = pa.Field(isin=["paper", "rock", "scissors"])
    width: pd.Int64Dtype = pa.Field(ge=64)
    height: pd.Int64Dtype = pa.Field(ge=64)

Silver.validate(df, lazy=True)
```

<div class="mt-4 text-xl">
<p>Unit tests, but for data. You looked <strong>once</strong>. This looks every time.</p>
</div>
</div>
<div>

```text
SchemaErrors

column  check     row
sha256  unique    0
sha256  unique    4
label   isin      5
label   not null  6
width   not null  3
height  not null  3
```

<div class="callout mt-4 text-xl">
<p>England needed one line: <strong>rows out = rows in.</strong></p>
</div>
</div>
</div>
<div class="footline">Run on the table you just saw, with pandera 0.37 [11]. Output shortened.</div>

---

<h1>Bad data stops the run. A person fixes it</h1>
<StopLine />

```text
path,                                 action,   label,     reason
bronze/images/batch-002/img-002.png,  drop,     ,          half a download
bronze/images/batch-002/img-004.png,  relabel,  scissors,  not a lizard
```

<div class="callout mt-3 text-xl">
<p>Compare with the teammate: same fix, but now <strong>git knows who did it and why</strong>.</p>
</div>
<div class="footline">Spaces added for reading. A rule names one file by its full path.</div>

---
clicks: 1
---

<h1>Why is my model ‘perfect’?</h1>
<div class="text-xl mb-3">
<p>It finds the most similar training image and copies the label. It has learned <strong>nothing</strong>.</p>
</div>
<PerfectModel :shown="$clicks > 0">
<div class="text-3xl">
<p>How can <strong>both</strong> numbers be true?</p>
</div>
</PerfectModel>
<div v-click="1" class="callout mt-4 text-xl">
<p><strong>Data leakage.</strong> 2,370 images, but only 21 hands. Every row is valid, so no schema complains. Split by <strong>hand</strong>, or test on hands from somewhere else.</p>
</div>
<div class="footline">Our measurement: nearest neighbour on pixels, hash split; guessing gives 33%. Leakage was found in 294 papers from 17 fields [12]. Images: [5].</div>

<!--
- Hashing keeps an image in its split. It can't see that two images are almost the same.
- So with today's hash split, a high test score proves little. The 372 images of other hands are the honest test.
- Also leakage: the same person in both splits, the future in the past, statistics computed before the split.
-->

---

<h1>Now somebody has to run all this</h1>
<PipelineComic />
<div class="mt-4 text-xl">
<p>“Is the pipeline literally running from your laptop?” “Don’t be silly, my laptop disconnects far too often to host a service we rely on. <strong>It’s running on my phone.</strong>”</p>
</div>
<div class="footline">Randall Munroe, <em>Data Pipeline</em>, <a href="https://xkcd.com/2054/">xkcd 2054</a>, CC BY-NC 2.5.</div>

---
clicks: 1
---

<h1>The run failed. Do you press “try again”?</h1>
<div class="strip">
  <div class="panel">
    <div class="mono">download: connection timed out</div>
    <div class="scene">
      <Robot :mood="$clicks > 0 ? 'happy' : 'worried'" :arms="$clicks > 0 ? 'up' : 'shrug'" :size="190" />
      <Say v-if="$clicks > 0">Third time lucky!</Say>
    </div>
    <div class="verdict" :class="{ shown: $clicks > 0 }"><p>Yes. The network has moods.</p></div>
  </div>
  <div class="panel hl">
    <div class="mono">check: “lizard” is not a label</div>
    <div class="scene">
      <Robot :mood="$clicks > 0 ? 'dead' : 'worried'" :arms="$clicks > 0 ? 'down' : 'shrug'" :size="190" />
      <div v-if="$clicks > 0" class="says">
        <span>try 1: lizard</span><span>try 2: lizard</span><span>try 3: <strong>still a lizard</strong></span>
      </div>
    </div>
    <div class="verdict" :class="{ shown: $clicks > 0 }"><p>No. Same file, same answer.</p></div>
  </div>
</div>
<div v-click="1" class="mt-5 text-xl">
<p>Trying again is only safe if <strong>running twice gives the same as running once</strong>. So each batch gets its own folder: download it twice, and you still have it once.</p>
</div>

<style>
.strip { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.strip .panel { padding: 0.8rem 1rem 0.7rem; border: 3px solid var(--ink); border-radius: 6px; background: var(--surface); }
.strip .mono { font-family: var(--font-mono); font-size: 1.08rem !important; font-weight: 700; }
.strip .scene { display: flex; gap: 1rem; align-items: center; height: 13.2rem; padding-left: 0.6rem; }
.strip .says { display: grid; gap: 0.5rem; font-family: var(--font-mono); font-size: 1.05rem; }
.strip .says strong { color: var(--accent); }
.strip .verdict p { margin: 0; }
.strip .verdict { font-size: 1.35rem; font-weight: 700; visibility: hidden; }
.strip .verdict.shown { visibility: visible; }
.strip .hl .verdict { color: var(--accent); }
</style>

---

<h1>An orchestrator babysits your scripts</h1>
<div class="grid grid-cols-[1fr_1.32fr] gap-6">
<div>

```python
@task(retries=3,
      retry_delay_seconds=[1, 2, 4])
def download_batches(): ...

@task   # no retries
def validate_silver(df): ...

@flow
def build():
    df = download_batches()
    df = validate_silver(df)
    save_gold(df)
```

</div>
<div>

```text
download_batches  ConnectionError
                  Retry 1/3 in 1 second
download_batches  ConnectionError
                  Retry 2/3 in 2 seconds
download_batches  Completed
validate_silver   SchemaErrors: lizard
validate_silver   Failed
build             Failed
$ echo $?
1
```

</div>
</div>
<div class="grid grid-cols-3 gap-6 mt-5 text-xl">
<div class="col">
<p><strong>It tries again</strong> where that helps</p>
</div>
<div class="col">
<p><strong>It keeps a log</strong> of every step</p>
</div>
<div class="col hl">
<p><strong>It fails loudly</strong>. Gold is safe</p>
</div>
</div>
<div class="footline">Prefect 3.9 [13]. Our run, in a terminal, with a Wi-Fi that fails twice; output shortened. In the exercises, download and build are two separate flows.</div>

<!--
- Airflow and Dagster do the same job. A script on a schedule is a fine start, until it fails at night.
-->

---

<h1>Today: a pipeline that says no</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>
<ol class="steps text-lg">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/data_layers/">Data layers and versioning</a></strong></div><div>Bronze, silver, gold, and the graph behind your model</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/labeling/">Labeling</a></strong></div><div>150 images without labels. You are the annotator</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/validation/">Validation</a></strong></div><div>You get a broken batch. Make the run fail, then fix it</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/pipelines/">Pipelines</a></strong></div><div>One command from bronze to gold, on any machine</div></li>
</ol>
<div class="callout mt-3 text-xl">
<p>In week 3 the new images are <strong>photos of your own hands</strong>. You will run this same pipeline again.</p>
</div>
<div class="mt-3 text-xl">
<p><strong>No group yet?</strong> Come down after the lecture.</p>
</div>
</div>
<LifecycleLoop :highlight="['Data', 'Feedback']" center="this part reruns" :size="370" />
</div>

---

<h1>Sources</h1>
<div class="sources">
<p>[1] Johns Hopkins CSSE, <a href="https://github.com/CSSEGISandData/COVID-19/tree/master/csse_covid_19_data/csse_covid_19_daily_reports">COVID-19 daily reports</a>, 27 September to 4 October 2020</p>
<p>[2] BBC News, <a href="https://www.bbc.com/news/technology-54423988">Excel: Why using Microsoft’s tool caused Covid-19 results to be lost</a>, 5 October 2020</p>
<p>[3] Public Health England, <a href="https://www.gov.uk/government/news/phe-statement-on-delayed-reporting-of-covid-19-cases">Statement on delayed reporting of COVID-19 cases</a>, 4 October 2020</p>
<p>[4] Fetzer &amp; Graeber, <a href="https://warwick.ac.uk/fac/soc/economics/research/workingpapers/2020/twerp_1314_-_fetzer.pdf">Does Contact Tracing Work? Quasi-Experimental Evidence from an Excel Error in England</a>, 2020</p>
<p>[5] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the <a href="https://huggingface.co/datasets/skaftenicki/rock-paper-scissors">course mirror</a>, v1</p>
<p>[6] Sambasivan et al., <a href="https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/">“Everyone wants to do the model work, not the data work”</a>, CHI 2021</p>
<p>[7] Databricks, <a href="https://docs.databricks.com/aws/en/lakehouse/medallion">Medallion architecture</a>, read December 2026</p>
<p>[8] <a href="https://gdpr-info.eu/art-17-gdpr/">GDPR, Article 17: right to erasure</a></p>
<p>[9] Google, <a href="https://github.com/googlecreativelab/quickdraw-dataset">The Quick, Draw! Dataset</a>, CC BY 4.0</p>
<p>[10] Northcutt et al., <a href="https://arxiv.org/abs/2103.14749">Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks</a>, NeurIPS 2021</p>
<p>[11] <a href="https://pandera.readthedocs.io/en/stable/">pandera documentation</a></p>
<p>[12] Kapoor &amp; Narayanan, <a href="https://doi.org/10.1016/j.patter.2023.100804">Leakage and the reproducibility crisis in machine-learning-based science</a>, Patterns, 2023</p>
<p>[13] <a href="https://docs.prefect.io/v3/">Prefect documentation</a>, version 3.9</p>
</div>
