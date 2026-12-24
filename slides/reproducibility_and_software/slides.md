---
theme: ../theme
title: Reproducibility
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: reproducibility_and_software
duration: 45min
layout: cover
---

# Reproducibility

Last month it said 95%.

::figure::

<CoverScene />

---

# Who wrote this?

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

**More than half** of 1,576 researchers have failed to reproduce **their own** experiments [1].

</div>

<div class="footline">Comment: internet folklore, author unknown. Of course. [1] Baker, <i>1,500 scientists lift the lid on reproducibility</i>, Nature, 2016. Online survey.</div>

<style>
.slidev-layout pre { font-size: 1.05rem !important; }
.blame { margin-top: 0.8rem; }
</style>

---

# Take Monday's training script. Run it 21 times

<div class="text-2xl mb-6">

Same code, same images, same laptop. **Nobody changes anything.** How far apart are the best and the worst run?

</div>

<Quiz :options="['0 points. It is a computer', 'About 1 point', 'About 5 points', 'Almost 30 points']" :answer="3">

The worst run gets **66%**, the best one **95%**. All with Monday's course solution.

</Quiz>

---

# Nobody changed anything

<SeedDots />

<div class="callout text-xl mt-2">

You change the learning rate and go from 87% to 91%. **Did you improve anything?**

</div>

<div class="footline">Our measurement: the Day 1 solution, 10 epochs, 21 runs, PyTorch 2.7.1 on a GTX 1060. One dot is one run.</div>

<!--
- Mean 88, standard deviation 7 points. Nothing is broken: a small network, a small test set, no seed.
- So one run is an anecdote. Report the mean and spread of a few seeds.
-->

---
clicks: 3
---

# We are in a crisis!

<div class="text-2xl mb-7">Take somebody else's work. Try to get the same result again.</div>

<Crisis :step="$clicks" />

<div class="footline">[2] Begley & Ellis, Nature, 2012: papers picked because they claimed something new. [3] Raff, NeurIPS, 2019. [4] Pimentel et al., MSR, 2019.<br>One square is 1%. The three studies count success in different ways.</div>

---

# We are only humans

<div class="text-xl mb-2">

Same data, same question: **do referees give more red cards to players with darker skin?**

</div>

<ManyAnalysts />

<div class="text-xl mt-1">

20 teams say yes, 9 can't tell. **Every choice was defensible.** So write down which ones you made.

</div>

<div class="footline">[5] Silberzahn et al., <i>Many Analysts, One Data Set</i>, 2018. Odds ratios with 95% intervals, two of them cut off. Red: significant.</div>

<!--
- An odds ratio of 1 means no difference. 21 different sets of covariates among 29 teams.
-->

---

# Same model, same scan

<Hospitals />

<div class="text-xl mt-4">

One hospital upgraded a library. **If you can't reproduce it, nobody should trust it.** The EU agrees: high-risk AI systems will have to keep logs [6].

</div>

<div class="footline">An invented case. [6] EU AI Act, Article 12: automatic recording of events over the lifetime of the system. Applies from December 2027, for medical devices from August 2028.</div>

---

# Reproducibility is not binary

<Spectrum />

<div class="footline">Redrawn after [7] Peng, <i>Reproducible Research in Computational Science</i>, Science, 2011, Fig. 1. ML examples added.</div>

<!--
- Same weights: the script in the Config files module checks this. Same conclusion: means overlap within the error bars.
- Red box: that is what a container gives you.
-->

---
clicks: 3
---

# Nicki's hierarchy of reproducibility of ML

<Pyramid :step="$clicks" />

<!--
- Make sure that you document everything about your experiments. Each level up pins more and is harder to ship.
-->

---

# Level 1: what did I forget to tell you?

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

You want my number. **What do you have to ask me?**

</Discuss>

</div>

<div class="grid grid-cols-3 gap-7 mt-5 text-xl">
<div v-click class="col">

**On screen:** Adam, learning rate, batch size, epochs

</div>
<div v-click class="col">

**In another file:** dropout, image size, augmentation

</div>
<div v-click class="col hl">

**Nowhere:** the seed

</div>
</div>

<div class="footline">Monday's solution, shortened. [3] Raff: papers that state their hyperparameters are easier to reproduce (p < 0.00001).</div>

<style>
.script pre { font-size: 0.95rem !important; }
</style>

---

# One missing line

<Pyramid :lit="1" />

<SeedDots seeded />

<div v-click="2" class="callout text-xl mt-4">

Somebody tried **10,000 seeds** on CIFAR-10: 89.0% to 90.8%. The paper is called <b>"torch.manual_seed(3407) is all you need"</b> [8]. Pick yours **before** you look.

</div>

<div class="footline">Our measurement, as before; the seeded run is on the CPU. [8] Picard, 2021.</div>

---

# Hydra keeps the lab notebook for you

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

One folder per run, with the **exact config** in it. No more editing numbers in the script.

</div>

<div class="footline">Run with hydra-core 1.3. The module "Config files" is optional; the habit is not.</div>

<style>
.hydra pre { font-size: 1.02rem !important; line-height: 1.75 !important; }
.hydra pre + pre, .hydra [class*='slidev-code'] + div { margin-top: 1rem; }
.hydra .tree pre { font-size: 0.9rem !important; }
</style>

---

# A config is the plan. A run is what happened

<Pyramid :lit="1" />

<RunCard />

<div class="text-xl mt-4">

With **Weights & Biases** (or MLflow) you can still answer "where did the 95% come from?" in June.

</div>

<div class="footline">Example run. Fields as on the page of a W&B run, see the module "Logging".</div>

---
clicks: 1
---

# Level 2: same seed, change one thing

<Pyramid :lit="2" />

<OneChange :step="$clicks" />

<div class="mt-4">
<Discuss v-if="$clicks === 0" label="Hands up, row by row">

Do I get **90.6%** again?

</Discuss>
<div v-else class="callout text-xl">

The **same software** and the **same hardware** are the minimum. On a GPU you also need **deterministic mode** [9].

</div>
</div>

<div class="footline">Our measurement: the Day 1 solution, seed 42, PyTorch 2.7.1 unless stated. [9] PyTorch, <i>Reproducibility</i>.</div>

<!--
- GPU: dropout draws from another random generator, so 76.1%. Again on the GPU: sums run in another order, so 75.8%.
- PyTorch's deterministic mode helps: 84.4% twice on the GPU, same fingerprint. Slower, and not every operation has it.
-->

---

# For Python: just use a package management system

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

**5** wishes, **52** packages. Commit **both** files: `uv sync --locked` installs the receipt.

</div>

<div class="footline">Our own Rock-Paper-Scissors project, locked on 24 December 2026 with PyTorch for CPU.</div>

---

# 2019: one chemistry script, four computers

<FourComputers :reveal="$clicks > 0" />

<div class="grid grid-cols-[1fr_1fr] gap-8 mt-2 text-xl items-center">

<Discuss>

Same script, same input files. **What is different?**

</Discuss>

<div v-click>

The **order of the files**. Python's `glob` returns them in whatever order the system likes, and the script paired them up wrong. The fix is `sorted()`.

</div>
</div>

<div class="footline">[10] Neupane et al., Organic Letters, 2019: predicted NMR shift (ppm) of one carbon atom. The script came with a protocol cited over 130 times.</div>

<!--
- Windows 10 and Mavericks happened to be right. Same code and same data are not enough: the system underneath matters.
-->

---

# Level 3: hand over your computer

<Pyramid :lit="3" />

<ShipIt />

<div class="text-xl mt-4">

A **container image** is the part of your computer that your script needs, as a file you can send.

</div>

---
clicks: 1
---

# VM is isolation of machines, while containers is isolation of processes

<Stacks :step="$clicks" />

<div class="footline">[11] Docker, <i>What is a container?</i> On macOS and Windows, Docker Desktop runs your containers inside one small Linux VM.</div>

<!--
- A VM pretends to be a whole computer. A container is a normal process that can only see its own files.
-->

---
clicks: 3
---

# Recipe, frozen pizza, hot pizza

<Pyramid :lit="3" />

<Pizza :step="$clicks" />

---

# Your first Dockerfile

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

**Lines 1-2.** Somebody else's image, with Linux, Python and uv. Work in `/app`

</div>
<div v-click="2">

**Lines 3-4.** Monday's receipt, installed

</div>
<div v-click="3">

**Lines 5-7.** Your code and configs, last

</div>
<div v-click="4">

**Line 8.** What it runs

</div>
</div>
</div>

<div v-click="5" class="callout text-xl mt-5">

Eight lines, and your neighbour needs neither your Python, nor your packages, nor you.

</div>

<div class="footline">Shortened from the module "Docker". <b>-v</b> lends your data folder to the container.</div>

<style>
.docker pre { font-size: 0.98rem !important; }
.docker pre + pre { margin-top: 0.9rem; }
.notes p { margin: 0 0 0.9rem; line-height: 1.35; }
</style>

---

# You fix a typo in `train.py`. What is built again?

<Rebuild :step="$clicks" />

<div v-click="1" class="callout text-xl mt-2">

Every line is a **layer**. Change one, and everything after it is built again.

</div>

<div class="footline">[12] Docker, <i>Docker build cache</i>. 52 packages: our Rock-Paper-Scissors project.</div>

---

# A container gets you almost to the top

<Pyramid :lit="3" />

<BoxLimits />

<div class="callout text-xl mt-5">

And **tags move**: `python:3.12` is a different image next month. The digest, `python@sha256:…`, never is [12].

</div>

<div class="footline">[12] Docker, <i>Building best practices</i>.</div>

<!--
- Images are built for one kind of CPU: a new Mac is arm64, most servers amd64. The module shows --platform.
-->

---

# The same question to a language model, 1,000 times

<ThousandAnswers />

<div class="grid grid-cols-2 gap-8 mt-4 text-xl">
<div class="col">

**Temperature 0, so no randomness.** But your request shares a batch with strangers, and the batch size changes the rounding.

</div>
<div v-click class="col hl">

**And the code it writes?** Of 300 projects built by coding agents, 32% did not run on a clean machine [14]. Try yours in a container.

</div>
</div>

<div class="footline">[13] He & Thinking Machines Lab, <i>Defeating Nondeterminism in LLM Inference</i>, 2025: Qwen3-235B, "Tell me about Richard Feynman". [14] Vangala et al., 2025.</div>

<!--
- Short on time? Skip this slide, nothing later needs it.
-->

---
clicks: 6
---

# A 6-step process for reproducible software

<SixSteps :step="$clicks" />

---

# Today: your neighbour gets your number

<div class="grid grid-cols-[1.15fr_1fr] gap-10 items-center">
<ol class="steps text-xl">
<li><a href="https://skaftenicki.github.io/dtu_mlops/latest/s3_reproducibility/docker/"><b>Docker</b></a><br>Write a Dockerfile for your Rock-Paper-Scissors project and train inside it</li>
<li><a href="https://skaftenicki.github.io/dtu_mlops/latest/s3_reproducibility/config_files/"><b>Config files</b></a> (optional)<br>Hydra, a seed, and a script that compares the weights of two runs</li>
<li><a href="https://skaftenicki.github.io/dtu_mlops/latest/s3_reproducibility/logging/"><b>Logging</b></a><br>Track every run with Weights & Biases</li>
<li><b>Before you go home</b><br>Swap repositories. Do you get their number?</li>
</ol>
<LifecycleLoop :highlight="['Experiment', 'Train', 'Package']" center="today" :size="350" />
</div>

---

# Sources

<div class="sources">

[1] Baker, _1,500 scientists lift the lid on reproducibility_, Nature 533, 2016. [nature.com](https://www.nature.com/articles/533452a)

[2] Begley & Ellis, _Raise standards for preclinical cancer research_, Nature 483, 2012. [nature.com](https://www.nature.com/articles/483531a)

[3] Raff, _A Step Toward Quantifying Independently Reproducible Machine Learning Research_, NeurIPS 2019. [arxiv.org](https://arxiv.org/abs/1909.06674)

[4] Pimentel et al., _A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks_, MSR 2019. [PDF](https://leomurta.github.io/papers/pimentel2019a.pdf)

[5] Silberzahn et al., _Many Analysts, One Data Set_, AMPPS 1(3), 2018. [doi.org](https://doi.org/10.1177/2515245917747646)

[6] EU AI Act, Article 12: Record-keeping. [artificialintelligenceact.eu](https://artificialintelligenceact.eu/article/12/)

[7] Peng, _Reproducible Research in Computational Science_, Science 334, 2011. [PMC3383002](https://pmc.ncbi.nlm.nih.gov/articles/PMC3383002/)

[8] Picard, _Torch.manual_seed(3407) is all you need_, 2021. [arxiv.org](https://arxiv.org/abs/2109.08203)

[9] PyTorch, _Reproducibility_, version 2.16. [docs.pytorch.org](https://docs.pytorch.org/docs/2.16/notes/randomness.html)

[10] Neupane et al., _Characterization of Leptazolines A–D_, Organic Letters 21, 2019. [PMC6919963](https://pmc.ncbi.nlm.nih.gov/articles/PMC6919963/)

[11] Docker, _What is a container?_ [docs.docker.com](https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/)

[12] Docker, _Building best practices_ and _Docker build cache_. [practices](https://docs.docker.com/build/building/best-practices/), [cache](https://docs.docker.com/build/cache/)

[13] He & Thinking Machines Lab, _Defeating Nondeterminism in LLM Inference_, September 2025. [thinkingmachines.ai](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

[14] Vangala et al., _AI-Generated Code Is Not Reproducible (Yet)_, 2025. [arxiv.org](https://arxiv.org/abs/2512.22387)

Images behind our measurements: Rock-Paper-Scissors, L. Moroney, CC BY 2.0

</div>
