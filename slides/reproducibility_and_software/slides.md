---
theme: ../theme
title: Reproducibility
subtitle: Last month it said 95%.
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: reproducibility_and_software
duration: 45min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---

<h1>Who wrote this?</h1>

```js
// Dear programmer:
// When I wrote this code, only god and I knew how it worked.
// Now, only god knows it!
//
// Therefore, if you are trying to optimize this routine and it fails (most
// surely), please increase this counter as a warning for the next person:
//
// total_hours_wasted_here = 254
```

<div v-click class="blame">

```bash
$ git blame train.py        # git remembers who wrote it
> you, 3 weeks ago
```

</div>
<div v-click class="callout mt-4 text-xl">
<p><strong>More than half</strong> of 1,576 researchers have failed to reproduce <strong>their own</strong> experiments [1].</p>
</div>
<div class="footline">Comment: internet folklore, author unknown. Of course. [1] Baker, <em>1,500 scientists lift the lid on reproducibility</em>, Nature, 2016. Online survey.</div>

<style>
.slidev-layout pre { font-size: 1.05rem !important; }
.blame { margin-top: 0.8rem; }
</style>

---

<h1>Take Monday’s training script. Run it 21 times</h1>
<div class="text-2xl mb-6">
<p>Same code, same images, same laptop. <strong>Nobody changes anything.</strong> How far apart are the best and the worst run?</p>
</div>
<Quiz :options="['0 points. It is a computer', 'About 1 point', 'About 5 points', 'Almost 30 points']" :answer="3">
<p>The worst run gets <strong>66%</strong>, the best one <strong>95%</strong>. All with Monday’s course solution.</p>
</Quiz>

---

<h1>Nobody changed anything</h1>
<SeedDots />
<div class="callout text-xl mt-2">
<p>You change the learning rate and go from 87% to 91%. <strong>Did you improve anything?</strong></p>
</div>
<div class="footline">Our measurement: the Day 1 solution, 10 epochs, 21 runs, PyTorch 2.7.1 on a GTX 1060. One dot is one run.</div>

<!--
- Mean 88, standard deviation 7 points. Nothing is broken: a small network, a small test set, no seed.
- So one run is an anecdote. Report the mean and spread of a few seeds.
-->

---
clicks: 3
---

<h1>We are in a crisis!</h1>
<div class="text-2xl mb-7">Take somebody else’s work. Try to get the same result again.</div>
<Crisis :step="$clicks" />
<div class="footline">[2] Begley & Ellis, Nature, 2012: papers picked because they claimed something new. [3] Raff, NeurIPS, 2019. [4] Pimentel et al., MSR, 2019.<br data-visual-line-break>One square is 1%. The three studies count success in different ways.</div>

---

<h1>We are only humans</h1>
<div class="text-xl mb-2">
<p>Same data, same question: <strong>do referees give more red cards to players with darker skin?</strong></p>
</div>
<ManyAnalysts />
<div class="text-xl mt-1">
<p>20 teams say yes, 9 can’t tell. <strong>Every choice was defensible.</strong> So write down which ones you made.</p>
</div>
<div class="footline">[5] Silberzahn et al., <em>Many Analysts, One Data Set</em>, 2018. Odds ratios with 95% intervals, two of them cut off. Red: significant.</div>

<!--
- An odds ratio of 1 means no difference. 21 different sets of covariates among 29 teams.
-->

---

<h1>Same model, same scan</h1>
<Hospitals :lines="['You are fine. Go home.', 'SURGERY. NOW.']" />
<div class="text-xl mt-4">
<p>One hospital upgraded a library. <strong>If you can’t reproduce it, nobody should trust it.</strong> The EU agrees: high-risk AI systems will have to keep logs [6].</p>
</div>
<div class="footline">An invented case. [6] EU AI Act, Article 12: automatic recording of events over the lifetime of the system. Applies from December 2027, for medical devices from August 2028.</div>

---

<h1>Reproducibility is not binary</h1>
<Spectrum />
<div class="footline">Redrawn after [7] Peng, <em>Reproducible Research in Computational Science</em>, Science, 2011, Fig. 1. ML examples added.</div>

<!--
- Same weights: the script in the Config files module checks this. Same conclusion: means overlap within the error bars.
- Red box: that is what a container gives you.
-->

---
clicks: 3
---

<h1>Nicki’s hierarchy of reproducibility of ML</h1>
<Pyramid :step="$clicks" />

<!--
- Make sure that you document everything about your experiments. Each level up pins more and is harder to ship.
-->

---

<h1>Level 1: what did I forget to tell you?</h1>
<Pyramid :lit="1" />
<div class="grid grid-cols-[auto_1fr] gap-7 items-center script">

```python
model = MyAwesomeModel()
train_set, test_set = rock_paper_scissors()
loader = DataLoader(train_set, batch_size=32, shuffle=True)
optimizer = Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    for image, target in loader:
        optimizer.zero_grad()
        loss_fn(model(image), target).backward()
        optimizer.step()
```

<Discuss label="2 min, in pairs">
<p>You want my number. <strong>What do you have to ask me?</strong></p>
</Discuss>
</div>
<div class="grid grid-cols-3 gap-7 mt-5 text-xl">
<div v-click class="col">
<p><strong>On screen:</strong> Adam, learning rate, batch size, epochs</p>
</div>
<div v-click class="col">
<p><strong>In another file:</strong> dropout, image size, augmentation</p>
</div>
<div v-click class="col hl">
<p><strong>Nowhere:</strong> the seed</p>
</div>
</div>
<div class="footline">Monday’s solution, shortened. [3] Raff: papers that state their hyperparameters are easier to reproduce (p < 0.00001).</div>

<style>
.script pre { font-size: 0.95rem !important; }
</style>

---

<h1>One missing line</h1>
<Pyramid :lit="1" />
<SeedDots seeded />
<div v-click="2" class="callout text-xl mt-4">
<p>Somebody tried <strong>10,000 seeds</strong> on CIFAR-10: 89.0% to 90.8%. The paper is called <strong>“torch.manual_seed(3407) is all you need”</strong> [8]. Pick yours <strong>before</strong> you look.</p>
</div>
<div class="footline">Our measurement, as before; the seeded run is on the CPU. [8] Picard, 2021.</div>

---

<h1>Hydra keeps the lab notebook for you</h1>
<Pyramid :lit="1" />
<div class="grid grid-cols-[1.45fr_1fr] gap-6 hydra">
<div>

```python
@hydra.main(
    config_path="configs",
    config_name="config",
    version_base="1.3",
)
def train(cfg):
    torch.manual_seed(cfg.seed)
    model = MyAwesomeModel()
    optimizer = Adam(model.parameters(), lr=cfg.lr)
```

```bash
uv run train.py lr=3e-4
```

</div>
<div class="tree">

```yaml
# configs/config.yaml
lr: 1e-3
batch_size: 32
seed: 42
```

<div v-click>

```txt
outputs/2027-01-06/10-31-07/
├── train.log
└── .hydra/
    ├── config.yaml
    ├── hydra.yaml
    └── overrides.yaml
```

</div>
</div>
</div>
<div v-after class="text-xl mt-4">
<p>One folder per run, with the <strong>exact config</strong> in it. No more editing numbers in the script.</p>
</div>
<div class="footline">Run with hydra-core 1.3. The module “Config files” is optional; the habit is not.</div>

<style>
.hydra pre { font-size: 1.02rem !important; line-height: 1.75 !important; }
.hydra pre + pre, .hydra [class*='slidev-code'] + div { margin-top: 1rem; }
.hydra .tree pre { font-size: 0.9rem !important; }
</style>

---

<h1>A config is the plan. A run is what happened</h1>
<Pyramid :lit="1" />
<div class="card">
<div class="top"><simple-icons-weightsandbiases class="logo" /><div><strong>run</strong> misty-paper-42</div><span>finished</span></div>
<div class="group">
  <div class="q">What did I ask for?</div>
  <div>
    <div class="row"><span>config</span><div class="mono">seed 42, lr 0.001, batch 32</div></div>
    <div class="row"><span>command</span><div class="mono">train.py epochs=10</div></div>
  </div>
</div>
<div class="group">
  <div class="q">What did it run on?</div>
  <div>
    <div class="row"><span>git commit</span><div class="mono">07c4179</div></div>
    <div class="row"><span>packages</span><div class="mono">torch 2.7.1, and all the rest</div></div>
    <div class="row"><span>machine</span><div class="mono">Linux, i7-7700HQ</div></div>
  </div>
</div>
<div class="group">
  <div class="q">What came out?</div>
  <div>
    <div class="row"><span>accuracy</span><div class="mono">90.6%</div></div>
    <div class="row"><span>model</span><div class="mono">rps-model:v3</div></div>
  </div>
</div>
</div>
<div class="text-xl mt-4">
<p>With <strong>Weights &amp; Biases</strong> (or MLflow) you can still answer “where did the 95% come from?” in June.</p>
</div>
<div class="footline">Example run. Fields as on the page of a W&B run, see the module “Logging”.</div>

<style>
.card { overflow: hidden; border: 2px solid var(--outline); border-radius: 8px; background: var(--surface); }
.card .top { display: flex; gap: 0.6rem; align-items: center; padding: 0.55rem 1.1rem; background: var(--line); font-size: 1.25rem; }
.card .logo { color: var(--ink); }
.card .top span { margin-left: auto; color: var(--muted); font-size: 1.05rem; }
.card .group { display: grid; grid-template-columns: 13.5rem 1fr; align-items: center; padding: 0.65rem 1.1rem; border-top: 1px solid var(--line); }
.card .q { color: var(--accent); font-size: 1.3rem; font-weight: 700; }
.card .row { display: grid; grid-template-columns: 8rem 1fr; align-items: center; min-height: 2.1rem; font-size: 1.15rem; }
.card .row span { color: var(--muted); }
.card .row .mono { padding: 0.1em 0.35em; font-family: var(--font-mono); font-size: 1.05rem !important; }
</style>

---
clicks: 1
---

<h1>Level 2: same seed, change one thing</h1>
<Pyramid :lit="2" />
<OneChange :step="$clicks" />
<div class="mt-4">
<Discuss v-if="$clicks === 0" label="Hands up, row by row">
<p>Do I get <strong>90.6%</strong> again?</p>
</Discuss>
<div v-else class="callout text-xl">
<p>The <strong>same software</strong> and the <strong>same hardware</strong> are the minimum. On a GPU you also need <strong>deterministic mode</strong> [9].</p>
</div>
</div>
<div class="footline">Our measurement: the Day 1 solution, seed 42, PyTorch 2.7.1 unless stated. [9] PyTorch, <em>Reproducibility</em>.</div>

<!--
- GPU: dropout draws from another random generator, so 76.1%. Again on the GPU: sums run in another order, so 75.8%.
- PyTorch's deterministic mode helps: 84.4% twice on the GPU, same fingerprint. Slower, and not every operation has it.
-->

---

<h1>For Python: just use a package management system</h1>

<style>
.slidev-layout h1 { font-size: 2.02rem; }
</style>

<Pyramid :lit="2" />
<Receipt>
<template #wish>

```toml
[project]
name = "rps"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "torch>=2.7",
    "torchvision",
    "matplotlib",
    "hydra-core",
    "wandb",
]
```

</template>
</Receipt>
<div class="callout text-xl mt-5">
<p><strong>5</strong> wishes, <strong>52</strong> packages. Commit <strong>both</strong> files: <code>uv sync --locked</code> installs the receipt.</p>
</div>
<div class="footline">Our own Rock-Paper-Scissors project, locked on 24 December 2026 with PyTorch for CPU.</div>

---

<h1>2019: one chemistry script, four computers</h1>
<FourComputers :reveal="$clicks > 0" />
<div class="grid grid-cols-[1fr_1fr] gap-8 mt-2 text-xl items-center">
<Discuss label="Turn to your neighbour">
<p>Same script, same input files. <strong>What is different?</strong></p>
</Discuss>
<div v-click>
<p>The <strong>order of the files</strong>. Python’s <code>glob</code> returns them in whatever order the system likes, and the script paired them up wrong. The fix is <code>sorted()</code>.</p>
</div>
</div>
<div class="footline">[10] Neupane et al., Organic Letters, 2019: predicted NMR shift (ppm) of one carbon atom. The script came with a protocol cited over 130 times.</div>

<!--
- Windows 10 and Mavericks happened to be right. Same code and same data are not enough: the system underneath matters.
-->

---

<h1>Level 3: hand over your computer</h1>
<Pyramid :lit="3" />
<ShipIt :lines="['It works on my machine.', 'Nice. But we can’t ship your machine.', 'Hold my antenna.']" />
<div class="text-xl mt-4">
<p>A <strong>container image</strong> is the part of your computer that your script needs, as a file you can send.</p>
</div>

---
clicks: 1
---

<h1>VM is isolation of machines, while containers is isolation of processes</h1>
<Stacks :step="$clicks" />
<div class="footline">[11] Docker, <em>What is a container?</em> On macOS and Windows, Docker Desktop runs your containers inside one small Linux VM.</div>

<!--
- A VM pretends to be a whole computer. A container is a normal process that can only see its own files.
-->

---
clicks: 3
---

<h1>Recipe, frozen pizza, hot pizza</h1>
<Pyramid :lit="3" />
<Pizza :step="$clicks" />

---

<h1>Your first Dockerfile</h1>
<Pyramid :lit="3" />
<div class="grid grid-cols-[1.9fr_1fr] gap-7 docker">
<div>

```dockerfile {all|1-2|3-4|5-7|8|all}
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim
WORKDIR /app
COPY uv.lock pyproject.toml README.md ./
RUN uv sync --locked --no-install-project
COPY src/ src/
COPY configs/ configs/
RUN uv sync --locked
ENTRYPOINT ["uv", "run", "--no-sync", "src/rps/train.py"]
```

```bash
docker build -f train.dockerfile . -t train:latest
docker run --rm -v "$PWD/data:/app/data" train:latest
```

</div>
<div class="text-xl notes">
<div v-click="1">
<p><strong>Lines 1-2.</strong> Somebody else’s image, with Linux, Python and uv. Work in <code>/app</code></p>
</div>
<div v-click="2">
<p><strong>Lines 3-4.</strong> Monday’s receipt, installed</p>
</div>
<div v-click="3">
<p><strong>Lines 5-7.</strong> Your code and configs, last</p>
</div>
<div v-click="4">
<p><strong>Line 8.</strong> What it runs</p>
</div>
</div>
</div>
<div v-click="5" class="callout text-xl mt-5">
<p>Eight lines, and your neighbour needs neither your Python, nor your packages, nor you.</p>
</div>
<div class="footline">Shortened from the module “Docker”. <strong>-v</strong> lends your data folder to the container.</div>

<style>
.docker pre { font-size: 0.98rem !important; }
.docker pre + pre { margin-top: 0.9rem; }
.notes p { margin: 0 0 0.9rem; line-height: 1.35; }
</style>

---

<h1>You fix a typo in <code>train.py</code>. What is built again?</h1>
<Rebuild :step="$clicks" />
<div v-click="1" class="callout text-xl mt-2">
<p>Every line is a <strong>layer</strong>. Change one, and everything after it is built again.</p>
</div>
<div class="footline">[12] Docker, <em>Docker build cache</em>. 52 packages: our Rock-Paper-Scissors project.</div>

---

<h1>A container gets you almost to the top</h1>
<Pyramid :lit="3" />
<BoxLimits />
<div class="callout text-xl mt-5">
<p>And <strong>tags move</strong>: <code>python:3.12</code> is a different image next month. The digest, <code>python@sha256:…</code>, never is [12].</p>
</div>
<div class="footline">[12] Docker, <em>Building best practices</em>.</div>

<!--
- Images are built for one kind of CPU: a new Mac is arm64, most servers amd64. The module shows --platform.
-->

---

<h1>The same question to a language model, 1,000 times</h1>
<ThousandAnswers />
<div class="grid grid-cols-2 gap-8 mt-4 text-xl">
<div class="col">
<p><strong>Temperature 0, so no randomness.</strong> But your request shares a batch with strangers, and the batch size changes the rounding.</p>
</div>
<div v-click class="col hl">
<p><strong>And the code it writes?</strong> Of 300 projects built by coding agents, 32% did not run on a clean machine [14]. Try yours in a container.</p>
</div>
</div>
<div class="footline">[13] He & Thinking Machines Lab, <em>Defeating Nondeterminism in LLM Inference</em>, 2025: Qwen3-235B, “Tell me about Richard Feynman”. [14] Vangala et al., 2025.</div>

<!--
- Short on time? Skip this slide, nothing later needs it.
-->

---
clicks: 6
---

<h1>A 6-step process for reproducible software</h1>
<div class="six">
<div class="step" :class="{ off: $clicks < 1 }">
  <div class="icon"><logos-git-icon /></div>
  <div class="what">1. Use version control</div>
  <code>git commit</code>
  <div class="day">✓ Tuesday</div>
</div>
<div class="step" :class="{ off: $clicks < 2 }">
  <div class="icon"><mdi-cookie class="mono" /></div>
  <div class="what">2. Use templates</div>
  <code>cookiecutter</code>
  <div class="day">✓ Tuesday</div>
</div>
<div class="step" :class="{ off: $clicks < 3 }">
  <div class="icon"><logos-python /></div>
  <div class="what">3. Write down your dependencies</div>
  <code>uv.lock</code>
  <div class="day">✓ Monday</div>
</div>
<div class="step" :class="{ off: $clicks < 4 }">
  <div class="icon"><mdi-file-document-outline class="mono" /></div>
  <div class="what">4. Document your code</div>
  <code>README.md</code>
  <div class="day">every day</div>
</div>
<div class="step" :class="{ off: $clicks < 5 }">
  <div class="icon"><mdi-test-tube class="mono" /></div>
  <div class="what">5. Test your code</div>
  <code>pytest</code>
  <div class="day">next Monday</div>
</div>
<div class="step now" :class="{ off: $clicks < 6 }">
  <div class="icon"><logos-docker-icon /></div>
  <div class="what">6. Containerize your code</div>
  <code>docker build</code>
  <div class="day">today</div>
</div>
</div>

<style>
.six { display: grid; }
.six .step { display: grid; grid-template-columns: 3.4rem 1fr 12rem 9rem; gap: 1rem; align-items: center; height: 4rem; border-top: 1px solid var(--line); font-size: 1.55rem; transition: opacity 0.3s; }
.six .off { opacity: 0; }
.six .icon { display: grid; font-size: 2rem; place-items: center; }
.six .mono { color: var(--muted); }
.six .what { font-weight: 600; }
.six .day { color: var(--muted); font-size: 1.2rem; text-align: right; }
.six .now { border-color: var(--accent); }
.six .now .day, .six .now .what { color: var(--accent); font-weight: 700; }
</style>

---

<h1>Today: your neighbour gets your number</h1>
<div class="grid grid-cols-[1.15fr_1fr] gap-10 items-center">
<ol class="steps text-xl">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s3_reproducibility/docker/">Docker</a></strong></div><div>Write a Dockerfile for your Rock-Paper-Scissors project and train inside it</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s3_reproducibility/config_files/">Config files</a></strong> (optional)</div><div>Hydra, a seed, and a script that compares the weights of two runs</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s3_reproducibility/logging/">Logging</a></strong></div><div>Track every run with Weights & Biases</div></li>
<li><strong>Before you go home</strong><br data-visual-line-break>Swap repositories. Do you get their number?</li>
</ol>
<LifecycleLoop :highlight="['Experiment', 'Train', 'Package']" center="today" :size="350" />
</div>

---

<h1>Sources</h1>
<div class="sources">
<p>[1] Baker, <em>1,500 scientists lift the lid on reproducibility</em>, Nature 533, 2016. <a href="https://www.nature.com/articles/533452a">nature.com</a></p>
<p>[2] Begley &amp; Ellis, <em>Raise standards for preclinical cancer research</em>, Nature 483, 2012. <a href="https://www.nature.com/articles/483531a">nature.com</a></p>
<p>[3] Raff, <em>A Step Toward Quantifying Independently Reproducible Machine Learning Research</em>, NeurIPS 2019. <a href="https://arxiv.org/abs/1909.06674">arxiv.org</a></p>
<p>[4] Pimentel et al., <em>A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks</em>, MSR 2019. <a href="https://leomurta.github.io/papers/pimentel2019a.pdf">PDF</a></p>
<p>[5] Silberzahn et al., <em>Many Analysts, One Data Set</em>, AMPPS 1(3), 2018. <a href="https://doi.org/10.1177/2515245917747646">doi.org</a></p>
<p>[6] EU AI Act, Article 12: Record-keeping. <a href="https://artificialintelligenceact.eu/article/12/">artificialintelligenceact.eu</a></p>
<p>[7] Peng, <em>Reproducible Research in Computational Science</em>, Science 334, 2011. <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3383002/">PMC3383002</a></p>
<p>[8] Picard, <em>Torch.manual_seed(3407) is all you need</em>, 2021. <a href="https://arxiv.org/abs/2109.08203">arxiv.org</a></p>
<p>[9] PyTorch, <em>Reproducibility</em>, version 2.16. <a href="https://docs.pytorch.org/docs/2.16/notes/randomness.html">docs.pytorch.org</a></p>
<p>[10] Neupane et al., <em>Characterization of Leptazolines A–D</em>, Organic Letters 21, 2019. <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC6919963/">PMC6919963</a></p>
<p>[11] Docker, <em>What is a container?</em> <a href="https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/">docs.docker.com</a></p>
<p>[12] Docker, <em>Building best practices</em> and <em>Docker build cache</em>. <a href="https://docs.docker.com/build/building/best-practices/">practices</a>, <a href="https://docs.docker.com/build/cache/">cache</a></p>
<p>[13] He &amp; Thinking Machines Lab, <em>Defeating Nondeterminism in LLM Inference</em>, September 2025. <a href="https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/">thinkingmachines.ai</a></p>
<p>[14] Vangala et al., <em>AI-Generated Code Is Not Reproducible (Yet)</em>, 2025. <a href="https://arxiv.org/abs/2512.22387">arxiv.org</a></p>
<p>Images behind our measurements: Rock-Paper-Scissors, L. Moroney, CC BY 2.0</p>
</div>
