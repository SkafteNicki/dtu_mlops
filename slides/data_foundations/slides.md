---
theme: ../theme
title: Data foundations
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: data_foundations
duration: 45min
layout: cover
---

# Data foundations

Your starting point should always be the data in ML!

::figure::

<CoverScene />

---
clicks: 1
---

# October 2020: what happened this weekend?

<div class="text-xl">

New COVID-19 cases in the UK, per day. <span v-if="$clicks === 0"><b>Hands up:</b> does the weekend go up, down, or stay flat?</span><span v-else><b>The virus did not triple.</b> Somebody found the missing ones.</span>

</div>

<CasesChart :shown="$clicks > 0" class="mt-3" />

<div class="footline">[1] Johns Hopkins CSSE, daily reports for 28 September to 4 October 2020: day-to-day difference of the UK total.</div>

<!--
- Click after the vote. Then ask what could make the numbers jump like this.
-->

---

# The spreadsheet was full

<div class="grid grid-cols-[1fr_1.25fr] gap-9 items-center">
<div class="text-xl">

The labs sent text files. A script copied them into Excel, in the **old `.xls` format from 1987**.

It holds 65,536 rows. One test took several, so a sheet was full after about **1,400 people**.

<div class="callout mt-5 text-2xl">

“Further cases were **simply left off**.”

</div>

<div class="mt-5">

It took a week before anybody noticed.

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

# What a full spreadsheet costs

<PriceDots class="mt-2" />

<div class="callout mt-4 text-xl">

The code did its job and gave no error message. **The data was wrong.**

</div>

<div class="footline">One dot is 100 people. [3] Public Health England, 2020. [4] Fetzer & Graeber, 2020: their most careful estimate. They warn against taking the exact size at face value.</div>

<!--
- The two economists compared areas that lost many cases with areas that, by chance, lost few.
- The estimate is one study. The 15,841 is official.
-->

---
clicks: 1
---

# Same mistake, our model. Which run is broken?

<div class="text-xl mb-3">

We trained twice. For one run, the label file was **cut off after row 1,500**. Vote: A or B?

</div>

<TwoRuns :shown="$clicks > 0" />

<div class="footline">Our measurement: the model from day 1, 10 epochs. Images: Laurence Moroney, CC BY 2.0 [5].</div>

<!--
- The hint: A starts at 1.10 = ln 3, B at 0.77, close to ln 2. B only ever saw two classes.
- Three seeds: the cut run has the lower loss in all three.
-->

---

# It has never heard of scissors

<NoScissors />

<div class="callout mt-5 text-2xl">

Bad code crashes. **Bad data trains**, and the loss looks great.

</div>

<div class="footline">Our measurement, run B on the 372 images of the test set. The file is sorted by name: paper, rock, scissors. Scissors begin at row 1,581. Images: [5].</div>

<!--
- The same in all three seeds: 0 of 124 scissors.
-->

---
layout: quote
author: An AI practitioner. Of the 53 people in the study, 92% had seen bad data come back to bite them later [6]
---

> Everyone wants to do the **model work**,<br>not the data work.

<div class="footline">[6] Sambasivan et al., <i>Data Cascades in High-Stakes AI</i>, CHI 2021.</div>

---

# Today we build the part that would have noticed

<FourJobs />

<!--
- The map of the lecture and of the exercises: from the top, then left to right.
-->

---
clicks: 1
---

# A teammate “fixes” three images in your data folder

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

<Discuss :min="2">

Nothing crashes. **What is broken now?** Find three things.

</Discuss>

</div>

<div v-click="1" class="grid grid-cols-3 gap-6 mt-7 text-xl">
<div class="col hl">

### Monday’s model

The data it learned from no longer exists.

</div>
<div class="col">

### Your copy

Same file names as theirs, other images.

</div>
<div class="col">

### The reason

What was wrong? Only your teammate knows.

</div>
</div>

<style>
pre.shiki { font-size: 1.02rem !important; }
.col h3 { font-size: 1.5rem; }
</style>

---

# Bronze, silver, gold: three folders and one rule

<DataLayers />

<div class="footline">Names from the lakehouse world [7]. You may know them as raw, interim and processed. Images: [5].</div>

<!--
- The rule is under bronze: only add, never edit. New images are a new batch folder.
-->

---

# Version the pipeline, not the data

<KeepTwo />

<div class="grid grid-cols-[1.1fr_1fr] gap-8 mt-6">
<div>

```bash
rm -rf data/silver data/gold
```

<div class="mt-3 text-xl">

Would you dare to run this on a Friday? **If you sweat, something is not in bronze or in git.**

</div>

</div>
<div class="callout text-xl">

**When not to:** the build takes days, or gives new bytes each time. Then save a snapshot of the output too. DVC and lakeFS do that.

</div>
</div>

<!--
- "Same bytes" is the price: no timestamps, no unsorted file lists, pinned versions. Yesterday's lecture.
-->

---

# Seed 42, 150 new images. How many old ones move?

```python
n = len(images)   # 2,370, and then 2,520
order = np.random.default_rng(42).permutation(n)
train, val, test = np.split(order, [int(0.8 * n), int(0.9 * n)])
```

<Quiz class="mt-5" :columns="3" :options="['None, I set a seed', '6', '208']" :answer="2">

**208 change split.** Six go from test to train: the model now studies its own exam questions. A seed fixes the shuffle, **not the list you shuffle**.

</Quiz>

<div class="footline">Our measurement on today’s two batches: 2,370 images, then 2,520.</div>

---

# Let the image decide

<div class="text-xl mb-4">

Hash the file, read the hash as a number, keep the last two digits. Add a million images, and **these four don’t move**.

</div>

<HashLine />

<div class="footline">Real files, real hashes: int(sha256, 16) % 100. Images that change split when the 150 arrive: 0. Images: [5].</div>

---
clicks: 1
---

# Which data made this model?

<Lineage :forward="$clicks > 0" class="mt-2" />

<div class="mt-5 text-xl">
<div v-if="$clicks === 0">

**Read it backwards:** model, gold, silver, bronze, and the commit that built each step.

</div>
<div v-else>

**Now read it forwards.** In week 3 the images are photos of real people. One of them wants theirs deleted, and in the EU that is often their right [8].

<div class="callout mt-3">

The one exception to “never touch bronze”. The graph shows where to look.

</div>

</div>
</div>

<div class="footline">Names as in today’s exercises. The commit is made up. <span v-if="$clicks > 0">[8] GDPR, Article 17. Old versions of a layer count as copies too.</span></div>

<!--
- Yesterday W&B tracked your runs. Today it also keeps a copy of silver and gold for training.
- Lose the copy, and you build it again.
-->

---
clicks: 1
---

# Label these four. No talking

<Doodles :shown="$clicks > 0" class="mt-1" />

<Discuss v-if="$clicks === 0" :min="1" label="On paper, alone, then compare" class="mt-4">

**One word per drawing.** How many do you and your neighbour agree on?

</Discuss>
<div v-else class="callout mt-4 text-xl">

People got a word and 20 seconds to draw it. The word became the label. **Is the label wrong, or the drawing?**

</div>

<div class="footline">Real drawings from <i>Quick, Draw!</i>, Google, CC BY 4.0 [9]: 50 million drawings, about 1 in 10 with a wrong label [10].</div>

<!--
- Let a few people shout their words before the click.
- Drawing 4 is the good fight: it does say "dog", in a way.
-->

---

# Ten famous test sets, all with wrong labels

<div class="grid grid-cols-[1.45fr_1fr] gap-8 items-center">
<LabelErrors />
<div class="text-xl">

<div class="big">2,916</div>

wrong labels among the 50,000 test images of ImageNet. We rank models by tenths of a percent on it.

<div class="callout mt-6">

Look at your data. **Also when you think you know it.**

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

# At which image does it stop being a rock?

<div class="text-xl mb-3">

Your model will copy your answer. **Show the number with your fingers.**

</div>

<ThumbSeries :shown="$clicks > 0" />

<div v-if="$clicks > 0" class="grid grid-cols-[1fr_1.15fr] gap-8 mt-3 items-center">
<div class="text-xl">

The dataset never doubts. So **write the rule down first**, then label 150 images.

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

# Eight rows, four problems. Find them

<FindErrors :shown="$clicks > 0">
<Discuss :min="2">

Which rows would you **not** train on? And which problem did your neighbour miss?

</Discuss>
</FindErrors>

<div class="footline">A silver table with a broken batch in it, paths and hashes shortened. You get one like it today. Images: [5].</div>

---

# Write down what you just found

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

Unit tests, but for data. You looked **once**. This looks every time.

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

England needed one line: **rows out = rows in.**

</div>

</div>
</div>

<div class="footline">Run on the table you just saw, with pandera 0.37 [11]. Output shortened.</div>

---

# Bad data stops the run. A person fixes it

<StopLine />

```text
path,                                 action,   label,     reason
bronze/images/batch-002/img-002.png,  drop,     ,          half a download
bronze/images/batch-002/img-004.png,  relabel,  scissors,  not a lizard
```

<div class="callout mt-3 text-xl">

Compare with the teammate: same fix, but now **git knows who did it and why**.

</div>

<div class="footline">Spaces added for reading. A rule names one file by its full path.</div>

---
clicks: 1
---

# Why is my model ‘perfect’?

<div class="text-xl mb-3">

It finds the most similar training image and copies the label. It has learned **nothing**.

</div>

<PerfectModel :shown="$clicks > 0">
<div class="text-3xl">

How can **both** numbers be true?

</div>
</PerfectModel>

<div v-click="1" class="callout mt-4 text-xl">

**Data leakage.** 2,370 images, but only 21 hands. Every row is valid, so no schema complains. Split by **hand**, or test on hands from somewhere else.

</div>

<div class="footline">Our measurement: nearest neighbour on pixels, hash split; guessing gives 33%. Leakage was found in 294 papers from 17 fields [12]. Images: [5].</div>

<!--
- Hashing keeps an image in its split. It can't see that two images are almost the same.
- So with today's hash split, a high test score proves little. The 372 images of other hands are the honest test.
- Also leakage: the same person in both splits, the future in the past, statistics computed before the split.
-->

---

# Now somebody has to run all this

<PipelineComic />

<div class="mt-4 text-xl">

“Is the pipeline literally running from your laptop?” “Don’t be silly, my laptop disconnects far too often to host a service we rely on. **It’s running on my phone.**”

</div>

<div class="footline">Randall Munroe, <i>Data Pipeline</i>, <a href="https://xkcd.com/2054/">xkcd 2054</a>, CC BY-NC 2.5.</div>

---
clicks: 1
---

# The run failed. Do you press “try again”?

<RetryStrip :shown="$clicks > 0" />

<div v-click="1" class="mt-5 text-xl">

Trying again is only safe if **running twice gives the same as running once**. So each batch gets its own folder: download it twice, and you still have it once.

</div>

---

# An orchestrator babysits your scripts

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

**It tries again** where that helps

</div>
<div class="col">

**It keeps a log** of every step

</div>
<div class="col hl">

**It fails loudly**. Gold is safe

</div>
</div>

<div class="footline">Prefect 3.9 [13]. Our run, in a terminal, with a Wi-Fi that fails twice; output shortened. In the exercises, download and build are two separate flows.</div>

<!--
- Airflow and Dagster do the same job. A script on a schedule is a fine start, until it fails at night.
-->

---

# Today: a pipeline that says no

<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>

<ol class="steps text-lg">
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/data_layers/">Data layers and versioning</a></b><br />Bronze, silver, gold, and the graph behind your model</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/labeling/">Labeling</a></b><br />150 images without labels. You are the annotator</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/validation/">Validation</a></b><br />You get a broken batch. Make the run fail, then fix it</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s4_data_foundations/pipelines/">Pipelines</a></b><br />One command from bronze to gold, on any machine</li>
</ol>

<div class="callout mt-3 text-xl">

In week 3 the new images are **photos of your own hands**. You will run this same pipeline again.

</div>
<div class="mt-3 text-xl">

**No group yet?** Come down after the lecture.

</div>

</div>
<LifecycleLoop :highlight="['Data', 'Feedback']" center="this part reruns" :size="370" />
</div>

---

# Sources

<div class="sources">

[1] Johns Hopkins CSSE, [COVID-19 daily reports](https://github.com/CSSEGISandData/COVID-19/tree/master/csse_covid_19_data/csse_covid_19_daily_reports), 27 September to 4 October 2020

[2] BBC News, [Excel: Why using Microsoft’s tool caused Covid-19 results to be lost](https://www.bbc.com/news/technology-54423988), 5 October 2020

[3] Public Health England, [Statement on delayed reporting of COVID-19 cases](https://www.gov.uk/government/news/phe-statement-on-delayed-reporting-of-covid-19-cases), 4 October 2020

[4] Fetzer & Graeber, [Does Contact Tracing Work? Quasi-Experimental Evidence from an Excel Error in England](https://warwick.ac.uk/fac/soc/economics/research/workingpapers/2020/twerp_1314_-_fetzer.pdf), 2020

[5] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the [course mirror](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors), v1

[6] Sambasivan et al., [“Everyone wants to do the model work, not the data work”](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/), CHI 2021

[7] Databricks, [Medallion architecture](https://docs.databricks.com/aws/en/lakehouse/medallion), read December 2026

[8] [GDPR, Article 17: right to erasure](https://gdpr-info.eu/art-17-gdpr/)

[9] Google, [The Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0

[10] Northcutt et al., [Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749), NeurIPS 2021

[11] [pandera documentation](https://pandera.readthedocs.io/en/stable/)

[12] Kapoor & Narayanan, [Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804), Patterns, 2023

[13] [Prefect documentation](https://docs.prefect.io/v3/), version 3.9

</div>
