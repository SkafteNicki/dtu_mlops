---
theme: ../theme
title: The cloud
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: cloud
duration: 35min
layout: cover
---

# The cloud

All the computers in the world, by the hour.

::figure::

<CoverScene />

---

# April 2008: a start-up changes one small thing

<div class="grid grid-cols-[1fr_1.95fr] gap-8 items-center">
<div class="text-xl">

Animoto turns your photos into a music video. On Monday they start making every new user's **first video for them**.

<Discuss label="Hands up" class="mt-5">

How many servers do they need on **Friday**?

</Discuss>

</div>
<AnimotoChart />
</div>

<div class="footline">[1] Barr, <i>Animoto – Scaling Through Viral Growth</i>, AWS News Blog, 2008. Bars: peak EC2 instances that day; Monday: the month before.</div>

<!--
- Take three guesses out loud before the next slide.
- Monday's bar is what they used in the month before: 50 to 100.
-->

---

# Friday: 3,400 servers

<div class="grid grid-cols-[1fr_1.95fr] gap-8 items-center">
<div class="text-xl">

The team didn't buy a single one of them.

<div class="callout mt-6">

Where would <b>you</b> find 3,300 extra servers by Friday? And what would you do with them a month later?

</div>

</div>
<AnimotoChart friday />
</div>

<div class="footline">[1] Barr, <i>Animoto – Scaling Through Viral Growth</i>, AWS News Blog, 2008. Bars: peak EC2 instances that day; Monday: the month before.</div>

---

# Buy and guess, or rent by the hour

<BuyOrRent />

<div class="callout mt-5" v-click>

**Flat demand? Then buying can win.** 37signals moved its computing back to servers it owns, and its yearly cloud bill went from $3.2M to $1.3M [2].

</div>

<div class="footline">Curves are illustrative. [2] Hansson, <i>Our cloud-exit savings will now top ten million over five years</i>, 2024.</div>

<!--
- ML training is the spiky kind: nothing for a week, then 100 runs the night before the deadline.
-->

---
layout: quote
---

> It is to data scientists what calculus was to mathematicians in the late 17th century: **The power of infinity**

<div class="footline">[3] Encyclopaedia Britannica, <i>Calculus</i>: Newton and Leibniz, independently.</div>

---
clicks: 2
---

# 100 training runs: four days or one hour, same price

<div class="grid grid-cols-[1.6fr_1fr] gap-10 items-center">
<SameArea :step="$clicks" />
<div>

<div class="big" style="font-size: 6.4rem">$56</div>

<div class="text-2xl">

for 100 GPU hours, whichever shape you pick.

</div>

<div class="text-muted mt-6">One GPU VM from today's exercises: $0.21 for the machine and $0.35 for the T4, per hour.</div>

</div>
</div>

<div class="footline">[4] Google Cloud, <i>VM</i> and <i>GPU pricing</i>, on-demand list prices for europe-west1, December 2026.</div>

<!--
- Same area, same price. Let the machines go to infinity and the waiting time goes to zero.
- The catch comes later: your GPU quota starts at 0 or 1.
-->

---

# What is the cloud?

<GrandmaStrip />

---

# In practice: data centers with software on top

<WhereItRuns />

<div class="mt-4">

Google has **43 regions**. Our machines, in `europe-west1`, stand in St. Ghislain, a small town in Belgium.

</div>

<div class="footline">[5] Google Cloud, <i>Cloud locations</i> and <i>Regions and zones</i>, December 2026. Drawing simplified.</div>

---

# Why does the cloud exist? One memo

<div class="grid grid-cols-[2.1fr_1fr] gap-8 items-center">
<div class="memo">

1. All teams will henceforth expose their data and functionality through service interfaces
2. Teams must communicate with each other through these interfaces
3. There will be no other form of interprocess communication allowed
4. It doesn't matter what technology they use
5. **All service interfaces, without exception, must be designed from the ground up to be externalizable to developers in the outside world**
6. Anyone who doesn't do this will be fired

<div class="small">Bezos's API mandate (c. 2002), as recalled by Steve Yegge (2011)</div>

</div>
<div class="text-xl">

Build every tool as if strangers will use it, and one day **you can sell it to them**.

<div class="callout mt-5">

It is this mindset of providing a lot of services that basically makes up cloud

</div>

</div>
</div>

<div class="footline">[6] Yegge, <i>Stevey's Google Platforms Rant</i>, 2011 (shortened).</div>

<style>
.memo { padding: 1rem 1.4rem 1.1rem; border: 1.5px solid var(--outline); background: var(--surface); }
.memo ol { margin: 0 0 0.6rem; }
.memo li { color: var(--muted); font-size: 1.05rem; }
.memo strong { display: block; margin: 0.3rem 0; color: var(--accent); font-size: 1.65rem; line-height: 1.22; }
</style>

---

# Three vendors hold 61% of the market

<div class="grid grid-cols-[1.35fr_1fr] gap-8 items-center mt-7">
<MarketShare />
<div class="text-2xl">

AWS are still the largest player in the cloud market. However the others are growing faster.

<div v-click class="callout mt-6">

We are going to take a look at **GCP**.

<div v-click>(because they gave me credits)</div>

</div>

</div>
</div>

<div class="footline">[7] Synergy Research Group, 29 October 2026: worldwide share of cloud infrastructure services, Q3 2026.</div>

---

# You have $50. Spend it on purpose

<div class="grid grid-cols-[1fr_1.55fr] gap-10 items-center">
<Coupon />
<div class="grid gap-5">
<div class="col hl">

### Where it comes from

A coupon link in a message on DTU Learn. One per student.

</div>
<div class="col">

### Where to watch it

**Billing → Reports** in the console. Look every day you use the cloud.

</div>
<div class="col">

### Not a DTU student?

Google's $300 trial allows **no GPUs**, and since November 2026 its credit doesn't pay for **Vertex AI**.

</div>
</div>
</div>

<div class="footline">[8] Google Cloud, <i>Free Google Cloud features and trial offer</i>: trials started or upgraded on or after 16 November 2026.</div>

---

# Most of an ML system is not ML. Rent the rest

<TechDebt :labels="{ 'Data Collection': 'Cloud Storage', 'Machine Resource Management': 'Compute Engine, Vertex AI', 'Serving Infrastructure': 'Cloud Run', Monitoring: 'Cloud Monitoring' }" />

<div class="mt-4">

The cloud provides services to help lower the technical debt

</div>

<div class="footline">[9] Sculley et al., <i>Hidden Technical Debt in Machine Learning Systems</i>, NeurIPS 2015, Fig. 1: "only a small fraction" is ML code. Redrawn, service names added.</div>

---

# Google sells 150+ services. What do you need?

<ServiceWall />

<Discuss :min="2" class="mt-7 text-2xl!">

You have rock-paper-scissors photos, a training script and a Dockerfile. Which **services** would you ask a cloud provider for? Name three.

</Discuss>

<div class="footline">[10] Google Cloud, <i>Products</i>, December 2026. One square per product.</div>

<!--
- Collect answers on the board in their words: "a computer", "a disk", "somewhere for my images".
- The next slide maps those words to product names.
-->

---

# These six get you a long way

<ServiceWall lit style="--cell: 20px" />

<div class="six">
<div><mdi-server /><b>Compute Engine</b>a computer</div>
<div><mdi-pail /><b>Cloud Storage</b>a bucket for data</div>
<div><mdi-hammer-wrench /><b>Cloud Build</b>builds Docker images</div>
<div><mdi-package-variant-closed /><b>Artifact Registry</b>stores Docker images</div>
<div><mdi-brain /><b>Vertex AI</b>trains, then cleans up<br><span class="small">now part of the Gemini platform</span></div>
<div><mdi-play-circle /><b>Cloud Run</b>runs containers<br><span class="small">jobs: the data pipeline<br>services, functions: tomorrow</span></div>
</div>

<div class="footline">[10] Google Cloud, <i>Products</i>, December 2026. Cloud Run functions: formerly Cloud Functions.<br />[11] Shankar et al., 2022: most of the ML engineers they interviewed used cloud storage and rented GPUs.</div>

<style>
.six { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem 1.2rem; margin-top: 1.4rem; font-size: 1.25rem; }
.six > div { position: relative; padding-left: 3.8rem; line-height: 1.25; }
.six svg { position: absolute; top: 0.1rem; left: 0; color: var(--accent); font-size: 3rem; }
.six b { display: block; font-size: 1.45rem; }
.six .small { font-size: 1rem; }
</style>

---
clicks: 3
---

# How they fit together

<CloudFlow :step="$clicks" />

<div class="footline">§ Section in the module "Using the cloud".</div>

<!--
- Click order: code, training, data, secrets. § marks the section of the module "Using the cloud" that teaches it.
- The pipeline is the one from Data foundations, now writing to a bucket instead of your disk.
-->

---
clicks: 1
---

# Two ways to train, and one of them cleans up

<TwoWaysToTrain :step="$clicks" />

<div class="grid grid-cols-2 gap-8 mt-2 text-xl">
<div class="col">

**Pick the VM** to try things out, look around and debug.

</div>
<div class="col">

**Pick the custom job** when it works and you want ten of them.

</div>
</div>

<div class="footline">Red is money for nothing. Not drawn to scale.</div>

---

# Forget a GPU VM at 17:00. When is your $50 gone?

<Quiz :options="['Before tomorrow\'s lecture', 'Saturday morning', 'On the last day of the course', 'Never. Google notices and stops it']" :answer="1">

<CreditDrain />

**Stop it before you go home.** Delete it when you are done: a stopped VM still pays for its disk.

</Quiz>

<div class="footline">[4] Google Cloud, <i>VM</i> and <i>GPU pricing</i>: n1-standard-4 with one T4 in europe-west1.<span v-click="1"> $50 / $0.559 = 89 hours, without the disk.</span></div>

---

# Three ways in, one API behind them

<ThreeWaysIn />

<div class="mt-5 code">

```bash
gcloud compute instances list                       # what am I paying for?
gcloud compute instances stop my-instance           # stop paying for this one
gcloud storage cp gold/train.pt gs://my-rps-bucket  # replaces gsutil
```

</div>

<div class="small mt-3">

Building the same project twice? Write it down: that is Infrastructure as Code, for example with Terraform.

</div>

<style>
.code :deep(pre) { font-size: 1.05rem !important; }
</style>

---

# Stuff you want to do VS stuff you have to do

<CakeAndBroccoli />

<div class="footline">Our drawing of Google Cloud's landing zone idea [12].</div>

<!--
- You came for the cake. Two bites of broccoli now: access and money.
-->

---

# Every permission is one sentence

<IamSentence />

<div class="callout mt-6">

Give the **lowest** permission that works. A reader can't delete your data by accident.

</div>

<div class="footline">After Google Cloud's IAM policy model [13].</div>

---

# Your code needs an identity too: a service account

<KeyOrBadge />

<div class="mt-4">

Leak a key with **Owner** rights and somebody else trains on your $50.

</div>

<div class="footline">[14] Google Cloud, <i>Best practices for managing service account keys</i> and <i>Workload Identity Federation with deployment pipelines</i>.</div>

---

# March 2020: a $7 budget and a $72,000 bill

<BudgetVsBill />

<div class="grid grid-cols-2 gap-9 mt-5 text-xl">
<div>

A start-up tests a web scraper on Cloud Run. Pages link back to each other, so it runs in circles and reads the database **116 billion times**. It takes two hours.

</div>
<div v-click class="callout">

**A budget sends an e-mail. It doesn't pull the plug.** The e-mail came too late. Google let the bill go, as a one-time gesture.

</div>
</div>

<div class="footline">[15] Chauhan, <i>We Burnt $72K testing Firebase + Cloud Run and almost went Bankrupt</i>, Milkie Way, 2020.</div>

<!--
- Ask before the click: what would have stopped it? (max-instances = 2; their own estimate is a $144 bill)
- New since then: spend caps, for Cloud Run and Vertex AI among others, but not for Compute Engine VMs.
-->

---

# A word of warning

<div class="grid grid-cols-[1.15fr_1fr] gap-8 items-center">
<div class="warn">

Working in the cloud is...**hard.**

⚠️ Everything takes longer: there is an extra layer of communication

⚠️ A lot of services to be confused about

⚠️ Quotas: your GPU limit starts at 0 or 1. **Ask first thing today**

⚠️ Permissions, permissions,

</div>
<div>
<div class="flex items-end"><Robot mood="dead" arms="down" :size="150" /><Say class="mb-16!">But it worked on my machine.</Say></div>

```text
Could not fetch resource:
Quota GPUS_ALL_REGIONS exceeded.
Limit: 0.0 globally
```

</div>
</div>

<div class="callout mt-4 text-xl">

The only way to learn is to use it. If you can, start simple and then scale up. **Let's take a look:** [console.cloud.google.com](https://console.cloud.google.com)

</div>

<style>
.warn { font-size: 1.35rem; }
.warn p { margin: 0.6rem 0; padding-left: 2.2rem; text-indent: -2.2rem; }
.warn p:first-child { padding-left: 0; text-indent: 0; font-size: 1.5rem; }
</style>

<!--
- Live, 4 minutes: create a VM and watch the price with a GPU; a bucket and its versioning switch.
- Then IAM & Admin, Quotas: ask for a GPU. Last, Billing, Reports. Delete the VM on screen.
-->

---

# Today: move your training off your laptop

<div class="grid grid-cols-[1.2fr_1fr] gap-8 items-center">
<div class="text-xl">

<ol class="steps">
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s6_the_cloud/cloud_setup/">Cloud setup</a></b><br>Claim the $50, install gcloud, ask for a GPU</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s6_the_cloud/using_the_cloud/">Using the cloud</a></b><br>VM, bucket, registry, and a custom job that cleans up after itself</li>
<li><b>Before you go home</b><br><code>gcloud compute instances list</code> should come back empty</li>
</ol>

</div>
<LifecycleLoop :highlight="['Data', 'Train', 'Package']" center="today" :size="385" />
</div>

---

# Sources

<div class="sources">

[1] Barr, _Animoto – Scaling Through Viral Growth_, AWS News Blog, 2008. [aws.amazon.com](https://aws.amazon.com/blogs/aws/animoto-scali)

[2] Hansson, _Our cloud-exit savings will now top ten million over five years_, 2024. [world.hey.com](https://world.hey.com/dhh/our-cloud-exit-savings-will-now-top-ten-million-over-five-years-c7d9b5bd)

[3] Encyclopaedia Britannica, _Calculus_. [britannica.com](https://www.britannica.com/science/calculus-mathematics)

[4] Google Cloud, _General-purpose VM pricing_ and _GPU pricing_, December 2026. [VMs](https://cloud.google.com/products/compute/pricing/general-purpose), [GPUs](https://cloud.google.com/products/compute/gpus-pricing)

[5] Google Cloud, _Cloud locations_ and _Regions and zones_. [locations](https://cloud.google.com/about/locations), [zones](https://docs.cloud.google.com/compute/docs/regions-zones)

[6] Yegge, _Stevey's Google Platforms Rant_, 2011. [cs.washington.edu](https://courses.cs.washington.edu/courses/cse452/22wi/papers/yegge-platform-rant.html)

[7] Synergy Research Group, _Cloud Market Growth Rate Surges to Well Over 50% per Year_, 29 October 2026. [srgresearch.com](https://www.srgresearch.com/articles/cloud-market-growth-rate-surges-to-well-over-50-per-year-q3-revenues-reach-168-billion)

[8] Google Cloud, _Free Google Cloud features and trial offer_. [docs.cloud.google.com](https://docs.cloud.google.com/free/docs/free-cloud-features)

[9] Sculley et al., _Hidden Technical Debt in Machine Learning Systems_, NeurIPS 2015. [PDF](https://github.com/SkafteNicki/dtu_mlops/blob/main/literature/Hidden_technical_debt_in_machine_learning_systems.pdf)

[10] Google Cloud, _Products_. [cloud.google.com](https://cloud.google.com/products)

[11] Shankar et al., _Operationalizing Machine Learning: An Interview Study_, 2022. [PDF](https://github.com/SkafteNicki/dtu_mlops/blob/main/literature/Operationalizing_Machine_Learning_An_Interview_Study.pdf)

[12] Google Cloud, _Landing zone design_. [docs.cloud.google.com](https://docs.cloud.google.com/architecture/landing-zones)

[13] Google Cloud, _IAM overview_. [docs.cloud.google.com](https://docs.cloud.google.com/iam/docs/overview)

[14] Google Cloud, [_Service account keys_](https://docs.cloud.google.com/iam/docs/best-practices-for-managing-service-account-keys) and [_Workload Identity Federation_](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines)

[15] Chauhan, _We Burnt $72K testing Firebase + Cloud Run_, Milkie Way, 2020. [archived copy](https://web.archive.org/web/20231203163806/https://blog.tomilkieway.com/72k-1/)

Photos of hands: Rock-Paper-Scissors, L. Moroney, CC BY 2.0

</div>
