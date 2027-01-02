---
theme: ../theme
title: The cloud
subtitle: Yesterday GitHub lent you a computer. Today you rent one.
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: cloud
duration: 45min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---

<h1>April 2008: a start-up changes one small thing</h1>
<div class="grid grid-cols-[1fr_1.95fr] gap-8 items-center">
<div class="text-xl">
<p>Animoto turns your photos into a music video. On Monday they start making every new user’s <strong>first video for them</strong>.</p>
<Discuss label="Hands up" class="mt-5">
<p>How many servers do they need on <strong>Friday</strong>?</p>
</Discuss>
</div>
<AnimotoChart />
</div>
<div class="footline">[1] Barr, <em>Animoto – Scaling Through Viral Growth</em>, AWS News Blog, 2008. Bars: peak EC2 instances that day; Monday: the month before.</div>

<!--
- Take three guesses out loud before the next slide.
- Monday's bar is what they used in the month before: 50 to 100.
-->

---

<h1>Friday: 3,400 servers</h1>
<div class="grid grid-cols-[1fr_1.95fr] gap-8 items-center">
<div class="text-xl">
<p>The team didn’t buy a single one of them.</p>
<div class="callout mt-6">
<p>Where would <strong>you</strong> find 3,300 extra servers by Friday? And what would you do with them a month later?</p>
</div>
</div>
<AnimotoChart friday />
</div>
<div class="footline">[1] Barr, <em>Animoto – Scaling Through Viral Growth</em>, AWS News Blog, 2008. Bars: peak EC2 instances that day; Monday: the month before.</div>

---

<h1>Buy and guess, or rent by the hour</h1>
<BuyOrRent />
<div class="callout mt-5" v-click>
<p><strong>Flat demand? Then buying can win.</strong> 37signals moved its computing back to servers it owns, and its yearly cloud bill went from $3.2M to $1.3M [2].</p>
</div>
<div class="footline">Curves are illustrative. [2] Hansson, <em>Our cloud-exit savings will now top ten million over five years</em>, 2024.</div>

<!--
- ML training is the spiky kind: nothing for a week, then 100 runs the night before the deadline.
-->

---
class: quote
---

<blockquote>
<p>It is to data scientists what calculus was to mathematicians in the late 17th century: <strong>The power of infinity</strong></p>
</blockquote>
<div class="footline">[3] Encyclopaedia Britannica, <em>Calculus</em>: Newton and Leibniz, independently.</div>

---
clicks: 2
---

<h1>100 training runs: four days or one hour, same price</h1>
<div class="grid grid-cols-[1.6fr_1fr] gap-10 items-center">
<SameArea :step="$clicks" />
<div>
<div class="big" style="font-size: 6.4rem">$56</div>
<div class="text-2xl">
<p>for 100 GPU hours, whichever shape you pick.</p>
</div>
<div class="text-muted mt-6">One GPU VM from today’s exercises: $0.21 for the machine and $0.35 for the T4, per hour.</div>
</div>
</div>
<div class="footline">[4] Google Cloud, <em>VM</em> and <em>GPU pricing</em>, on-demand list prices for europe-west1, December 2026.</div>

<!--
- Same area, same price. Let the machines go to infinity and the waiting time goes to zero.
- The catch comes later: your GPU quota starts at 0 or 1.
-->

---

<h1>What is the cloud?</h1>
<GrandmaStrip :lines="['Me: telling grandma what is this GCP that I work on', 'oh, so you’re renting computers?', 'You just insulted my entire industry']" />

---

<h1>In practice: data centers with software on top</h1>
<WhereItRuns />
<div class="mt-4">
<p>Google has <strong>43 regions</strong>. Our machines, in <code>europe-west1</code>, stand in St. Ghislain, a small town in Belgium.</p>
</div>
<div class="footline">[5] Google Cloud, <em>Cloud locations</em> and <em>Regions and zones</em>, December 2026. Drawing simplified.</div>

---

<h1>Why does the cloud exist? One memo</h1>
<div class="grid grid-cols-[2.1fr_1fr] gap-8 items-center">
<div class="memo">
<div class="small mb-2">Rules 1 to 4: teams only talk to each other through service interfaces.</div>
<ol start="5">
<li><strong>All service interfaces, without exception, must be designed from the ground up to be externalizable to developers in the outside world</strong></li>
<li>Anyone who doesn’t do this will be fired</li>
</ol>
<div class="small">Bezos’s API mandate (c. 2002), as recalled by Steve Yegge (2011)</div>
</div>
<div class="text-xl">
<p>Build every tool as if strangers will use it, and one day <strong>you can sell it to them</strong>.</p>
<div class="callout mt-5">
<p>It is this mindset of providing a lot of services that basically makes up cloud</p>
</div>
</div>
</div>
<div class="footline">[6] Yegge, <em>Stevey’s Google Platforms Rant</em>, 2011 (shortened).</div>

<!--
- Short on time? Skip this slide, nothing later needs it.
-->

<style>
.memo { padding: 1rem 1.4rem 1.1rem; border: 1.5px solid var(--outline); background: var(--surface); }
.memo ol { margin: 0 0 0.6rem; }
.memo li { color: var(--muted); font-size: 1.35rem; }
.memo strong { display: block; margin: 0.3rem 0; color: var(--accent); font-size: 2.05rem; line-height: 1.22; }
</style>

---

<h1>Three vendors hold 61% of the market</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-8 items-center mt-7">
<MarketShare />
<div class="text-2xl">
<p>AWS are still the largest player in the cloud market. However the others are growing faster.</p>
<div v-click class="callout mt-6">
<p>We are going to take a look at <strong>GCP</strong>.</p>
<div v-click><span>(because they gave me credits)</span></div>
</div>
</div>
</div>
<div class="footline">[7] Synergy Research Group, 29 October 2026: worldwide share of cloud infrastructure services, Q3 2026.</div>

---

<h1>You have $50. Spend it on purpose</h1>
<div class="grid grid-cols-[1fr_1.55fr] gap-10 items-center">
<Coupon />
<div class="grid gap-5">
<div class="col hl">
<h3>Where it comes from</h3>
<p>A coupon link in a message on DTU Learn. One per student.</p>
</div>
<div class="col">
<h3>Where to watch it</h3>
<p><strong>Billing → Reports</strong> in the console. Look every day you use the cloud.</p>
</div>
<div class="col">
<h3>Not a DTU student?</h3>
<p>Google’s $300 trial allows <strong>no GPUs</strong>, and since November 2026 its credit doesn’t pay for <strong>Vertex AI</strong>.</p>
</div>
</div>
</div>
<div class="footline">[8] Google Cloud, <em>Free Google Cloud features and trial offer</em>: trials started or upgraded on or after 16 November 2026.</div>

---

<h1>Most of an ML system is not ML. Rent the rest</h1>
<TechDebt :labels="{ 'Data Collection': 'Cloud Storage', 'Machine Resource Management': 'Compute Engine, Vertex AI', 'Serving Infrastructure': 'Cloud Run', Monitoring: 'Cloud Monitoring' }" />
<div class="mt-4">
<p>The cloud provides services to help lower the technical debt</p>
</div>
<div class="footline">[9] Sculley et al., <em>Hidden Technical Debt in Machine Learning Systems</em>, NeurIPS 2015, Fig. 1: “only a small fraction” is ML code. Redrawn, service names added.</div>

---

<h1>Google sells 150+ services. What do you need?</h1>
<ServiceWall />
<Discuss label="Turn to your neighbour" :min="2" class="mt-7 text-2xl!">
<p>You have rock-paper-scissors photos, a training script and a Dockerfile. Which <strong>services</strong> would you ask a cloud provider for? Name three.</p>
</Discuss>
<div class="footline">[10] Google Cloud, <em>Products</em>, December 2026. One square per product.</div>

<!--
- Collect answers on the board in their words: "a computer", "a disk", "somewhere for my images".
- The next slide maps those words to product names.
-->

---

<h1>These six get you a long way</h1>
<ServiceWall lit style="--cell: 20px" />
<div class="six">
<div><mdi-server /><div class="name">Compute Engine</div><div>a computer</div></div>
<div><mdi-pail /><div class="name">Cloud Storage</div><div>a bucket for data</div></div>
<div><mdi-hammer-wrench /><div class="name">Cloud Build</div><div>builds Docker images</div></div>
<div><mdi-package-variant-closed /><div class="name">Artifact Registry</div><div>stores Docker images</div></div>
<div><mdi-brain /><div class="name">Vertex AI</div><div>trains, then cleans up</div><div class="small">now part of the Gemini platform</div></div>
<div><mdi-play-circle /><div class="name">Cloud Run</div><div>runs containers</div><div class="small">jobs: the data pipeline<br data-visual-line-break>services, functions: tomorrow</div></div>
</div>
<div class="footline">[10] Google Cloud, <em>Products</em>, December 2026. Cloud Run functions: formerly Cloud Functions.<br data-visual-line-break>[11] Shankar et al., 2022: most of the ML engineers they interviewed used cloud storage and rented GPUs.</div>

<style>
.six { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem 1.2rem; margin-top: 1.4rem; font-size: 1.25rem; }
.six > div { position: relative; padding-left: 3.8rem; line-height: 1.25; }
.six svg { position: absolute; top: 0.1rem; left: 0; color: var(--accent); font-size: 3rem; }
.six .name { font-size: 1.45rem; font-weight: 700; }
.six .small { font-size: 1rem; }
</style>

---
clicks: 3
---

<h1>How they fit together</h1>
<CloudFlow :step="$clicks" />
<div class="footline">§ Section in the module “Using the cloud”.</div>

<!--
- Click order: code, training, data, secrets. § marks the section of the module "Using the cloud" that teaches it.
- The pipeline is the one from Data foundations, now writing to a bucket instead of your disk.
-->

---
clicks: 1
---

<h1>Two ways to train, and one of them cleans up</h1>
<TwoWaysToTrain :step="$clicks" />
<div class="grid grid-cols-2 gap-8 mt-2 text-xl">
<div class="col">
<p><strong>Pick the VM</strong> to try things out, look around and debug.</p>
</div>
<div class="col">
<p><strong>Pick the custom job</strong> when it works and you want ten of them.</p>
</div>
</div>
<div class="footline">Red is money for nothing. Not drawn to scale.</div>

---

<h1>Forget a GPU VM at 17:00. When is your $50 gone?</h1>
<Quiz :options="['Before tomorrow\'s lecture', 'Saturday morning', 'On the last day of the course', 'Never. Google notices and stops it']" :answer="1">
<CreditDrain />
<p><strong>Stop it before you go home.</strong> Delete it when you are done: a stopped VM still pays for its disk.</p>
</Quiz>
<div class="footline"><p>[4] Google Cloud, <em>VM</em> and <em>GPU pricing</em>: n1-standard-4 with one T4 in europe-west1.</p> <div v-click="1" class="inline"><span>$50 / $0.559 = 89 hours, without the disk.</span></div></div>

---

<h1>Three ways in, one API behind them</h1>
<div class="ways-in">
  <div class="ways">
    <div><mdi-cursor-default-click class="icon" /><strong>Google Cloud Console</strong><span>clicking, to find things</span></div>
    <div><mdi-console class="icon" /><strong>gcloud CLI</strong><span>typing, to repeat things</span></div>
    <div><mdi-language-python class="icon" /><strong>Your code</strong><span>to automate things</span></div>
  </div>
  <div class="arrows"><i>↓</i><i>↓</i><i>↓</i></div>
  <div class="api">the same Google Cloud APIs</div>
</div>
<div class="mt-5 code">

```bash
gcloud compute instances list                       # what am I paying for?
gcloud compute instances stop my-instance           # stop paying for this one
gcloud storage cp gold/train.pt gs://my-rps-bucket  # replaces gsutil
```

</div>
<div class="small mt-3">
<p>Building the same project twice? Write it down: that is Infrastructure as Code, for example with Terraform.</p>
</div>

<style>
.ways-in .ways, .ways-in .arrows { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.1rem; }
.ways-in .ways > div { display: grid; grid-template-columns: 3.3rem 1fr; column-gap: 0.7rem; align-items: center; padding: 1.1rem 0.9rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); }
.ways-in .icon { grid-row: span 2; font-size: 3.3rem; }
.ways-in strong { font-size: 1.3rem; line-height: 1.2; }
.ways-in span { color: var(--muted); font-size: 1.1rem; }
.ways-in .arrows i { font-size: 1.5rem; font-style: normal; line-height: 1.5; text-align: center; }
.ways-in .api { padding: 0.6rem; border-radius: 6px; background: var(--accent); color: var(--on-accent); font-size: 1.3rem; font-weight: 600; text-align: center; }
.code :deep(pre) { font-size: 1.05rem !important; }
</style>

---

<h1>Stuff you want to do VS stuff you have to do</h1>
<CakeAndBroccoli />
<div class="footline">Our drawing of Google Cloud’s landing zone idea [12].</div>

<!--
- You came for the cake. Two bites of broccoli now: access and money.
-->

---

<h1>Every permission is one sentence</h1>
<div class="iam">
<div class="part">
  <div class="q">Who?</div>
  <div class="glyph"><mdi-account-group /></div>
  <div class="a">your project group</div>
  <div class="sub">user, group or service account</div>
</div>
<div class="part">
  <div class="q">Can do what?</div>
  <div class="glyph"><mdi-eye /></div>
  <div class="a">read objects</div>
  <div class="sub">a role: Storage Object Viewer</div>
</div>
<div class="part">
  <div class="q">On which resource?</div>
  <div class="glyph"><mdi-pail /></div>
  <div class="a">the photo bucket</div>
  <div class="sub">bucket, VM or whole project</div>
</div>
<div class="part">
  <div class="q">Under which conditions?</div>
  <div class="glyph"><mdi-calendar-week /></div>
  <div class="a">Monday to Friday</div>
  <div class="sub">optional</div>
</div>
</div>
<div class="callout mt-6">
<p>Give the <strong>lowest</strong> permission that works. A reader can’t delete your data by accident.</p>
</div>
<div class="footline">After Google Cloud’s IAM policy model [13].</div>

<style>
.iam { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.8rem; }
.iam .part { padding: 1.2rem 0.6rem 1.2rem; border: 1.5px solid var(--outline); border-radius: 6px; background: var(--surface); text-align: center; }
.iam .q { color: var(--accent); min-height: 3.4rem; font-size: 1.3rem; line-height: 1.25; font-weight: 600; }
.iam .glyph { display: flex; justify-content: center; margin: 0.5rem 0 0.7rem; font-size: 6rem; }
.iam .a { font-size: 1.55rem; font-weight: 700; line-height: 1.2; }
.iam .sub { margin-top: 0.35rem; color: var(--muted); font-size: 1.15rem; line-height: 1.3; }
</style>

---

<h1>Your code needs an identity too: a service account</h1>
<KeyOrBadge />
<div class="mt-4">
<p>Leak a key with <strong>Owner</strong> rights and somebody else trains on your $50.</p>
</div>
<div class="footline">[14] Google Cloud, <em>Best practices for managing service account keys</em> and <em>Workload Identity Federation with deployment pipelines</em>.</div>

---

<h1>March 2020: a $7 budget and a $72,000 bill</h1>
<BudgetVsBill />
<div class="grid grid-cols-2 gap-9 mt-5 text-xl">
<div>
<p>A start-up tests a web scraper on Cloud Run. Pages link back to each other, so it runs in circles and reads the database <strong>116 billion times</strong>. <strong>The next day</strong> they see the bill.</p>
</div>
<div v-click class="callout">
<p><strong>A budget sends an e-mail. It doesn’t pull the plug.</strong> The e-mail came too late. Google let the bill go, as a one-time gesture.</p>
</div>
</div>
<div class="footline">[15] Chauhan, <em>We Burnt $72K testing Firebase + Cloud Run and almost went Bankrupt</em>, Milkie Way, 2020.</div>

<!--
- Ask before the click: what would have stopped it? (max-instances = 2; their own estimate is a $144 bill)
- New since then: spend caps, for Cloud Run and Vertex AI among others, but not for Compute Engine VMs.
-->

---

<h1>A word of warning</h1>
<div class="grid grid-cols-[1.15fr_1fr] gap-8 items-center">
<div class="warn">
<p>Working in the cloud is...<strong>hard.</strong></p>
<p>⚠️ Everything takes longer: there is an extra layer of communication</p>
<p>⚠️ A lot of services to be confused about</p>
<p>⚠️ Quotas: your GPU limit starts at 0 or 1. <strong>Ask first thing today</strong></p>
<p>⚠️ Permissions, permissions, permissions</p>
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
<p>The only way to learn is to use it. If you can, start simple and then scale up. <strong>Let’s take a look:</strong> <a href="https://console.cloud.google.com">console.cloud.google.com</a></p>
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

<h1>Today: move your training off your laptop</h1>
<div class="grid grid-cols-[1.2fr_1fr] gap-8 items-center">
<div class="text-xl">
<ol class="steps">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s6_the_cloud/cloud_setup/">Cloud setup</a></strong></div><div>Claim the $50, install gcloud, ask for a GPU</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s6_the_cloud/using_the_cloud/">Using the cloud</a></strong></div><div>VM, bucket, registry, and a custom job that cleans up after itself</div></li>
<li><strong>Before you go home</strong><br data-visual-line-break><code>gcloud compute instances list</code> should show nothing <code>RUNNING</code></li>
</ol>
</div>
<LifecycleLoop :highlight="['Data', 'Train', 'Package']" center="today" :size="385" />
</div>

---

<h1>Sources</h1>
<div class="sources">
<p>[1] Barr, <em>Animoto – Scaling Through Viral Growth</em>, AWS News Blog, 2008. <a href="https://aws.amazon.com/blogs/aws/animoto-scali">aws.amazon.com</a></p>
<p>[2] Hansson, <em>Our cloud-exit savings will now top ten million over five years</em>, 2024. <a href="https://world.hey.com/dhh/our-cloud-exit-savings-will-now-top-ten-million-over-five-years-c7d9b5bd">world.hey.com</a></p>
<p>[3] Encyclopaedia Britannica, <em>Calculus</em>. <a href="https://www.britannica.com/science/calculus-mathematics">britannica.com</a></p>
<p>[4] Google Cloud, <em>General-purpose VM pricing</em> and <em>GPU pricing</em>, December 2026. <a href="https://cloud.google.com/products/compute/pricing/general-purpose">VMs</a>, <a href="https://cloud.google.com/products/compute/gpus-pricing">GPUs</a></p>
<p>[5] Google Cloud, <em>Cloud locations</em> and <em>Regions and zones</em>. <a href="https://cloud.google.com/about/locations">locations</a>, <a href="https://docs.cloud.google.com/compute/docs/regions-zones">zones</a></p>
<p>[6] Yegge, <em>Stevey’s Google Platforms Rant</em>, 2011. <a href="https://courses.cs.washington.edu/courses/cse452/22wi/papers/yegge-platform-rant.html">cs.washington.edu</a></p>
<p>[7] Synergy Research Group, <em>Cloud Market Growth Rate Surges to Well Over 50% per Year</em>, 29 October 2026. <a href="https://www.srgresearch.com/articles/cloud-market-growth-rate-surges-to-well-over-50-per-year-q3-revenues-reach-168-billion">srgresearch.com</a></p>
<p>[8] Google Cloud, <em>Free Google Cloud features and trial offer</em>. <a href="https://docs.cloud.google.com/free/docs/free-cloud-features">docs.cloud.google.com</a></p>
<p>[9] Sculley et al., <em>Hidden Technical Debt in Machine Learning Systems</em>, NeurIPS 2015. <a href="https://github.com/SkafteNicki/dtu_mlops/blob/main/literature/Hidden_technical_debt_in_machine_learning_systems.pdf">PDF</a></p>
<p>[10] Google Cloud, <em>Products</em>. <a href="https://cloud.google.com/products">cloud.google.com</a></p>
<p>[11] Shankar et al., <em>Operationalizing Machine Learning: An Interview Study</em>, 2022. <a href="https://github.com/SkafteNicki/dtu_mlops/blob/main/literature/Operationalizing_Machine_Learning_An_Interview_Study.pdf">PDF</a></p>
<p>[12] Google Cloud, <em>Landing zone design</em>. <a href="https://docs.cloud.google.com/architecture/landing-zones">docs.cloud.google.com</a></p>
<p>[13] Google Cloud, <em>IAM overview</em>. <a href="https://docs.cloud.google.com/iam/docs/overview">docs.cloud.google.com</a></p>
<p>[14] Google Cloud, <a href="https://docs.cloud.google.com/iam/docs/best-practices-for-managing-service-account-keys"><em>Service account keys</em></a> and <a href="https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines"><em>Workload Identity Federation</em></a></p>
<p>[15] Chauhan, <em>We Burnt $72K testing Firebase + Cloud Run</em>, Milkie Way, 2020. <a href="https://web.archive.org/web/20231203163806/https://blog.tomilkieway.com/72k-1/">archived copy</a></p>
<p>Photos of hands: Rock-Paper-Scissors, L. Moroney, CC BY 2.0</p>
</div>
