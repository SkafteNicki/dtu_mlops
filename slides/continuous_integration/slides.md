---
theme: ../theme
title: Continuous integration
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: continuous_integration
duration: 45min
layout: cover
---

# Continuous integration

Somebody has to say no. Let it be a machine.

::figure::

<CoverScene />

---
clicks: 1
---

# August 2012: new code for eight servers

<div class="text-xl mb-4">

Knight Capital trades shares. A technician copies new code to its servers. **One is forgotten.**

</div>

<EightServers :old="[7]" />

<div class="text-2xl font-600 mt-2 mb-3">The market opens, and 212 orders reach that server. How many trades come out?</div>

<Quiz :columns="3" :options="['212', '21,200', '4 million']" :answer="2">

The old code no longer knew when an order was filled. So **it never stopped**.

</Quiz>

<div class="footline">[1] SEC, order against Knight Capital, 2013. The code on the eighth server was last used in 2003.</div>

---
clicks: 1
---

# So they remove the new code from the other seven

<div class="text-2xl mb-5">

<span v-if="$clicks === 0">Orders are flying out, and the new code is the suspect.</span><span v-else><b>Worse.</b> Now all eight servers run the broken code.</span>

</div>

<EightServers :old="$clicks > 0 ? [0, 1, 2, 3, 4, 5, 6, 7] : [7]" />

<Discuss v-if="$clicks === 0" label="Hands up" class="mt-10 text-2xl">

Does that make it **better**, or **worse**?

</Discuss>

<div v-if="$clicks > 0" class="grid grid-cols-3 gap-8 mt-9">
<div>
<div class="big">45</div>
<div class="text-xl mt-2">minutes, and then they got it stopped</div>
</div>
<div>
<div class="big">$460M</div>
<div class="text-xl mt-2">lost. That is $170,000 every second</div>
</div>
<div>
<div class="big">97</div>
<div class="text-xl mt-2">automatic e-mails had warned them <b>before</b> the market opened</div>
</div>
</div>

<div class="footline">[1] SEC, 2013, paragraphs 17, 19 and 27. Dollars per second: our division.</div>

<!--
- The e-mails said "Power Peg disabled". They were not made as alerts, and nobody acted on them.
- Keep the 97 in mind, they come back twice.
-->

---

# The bug was seven years old

<SevenYears class="mt-1" />

<div class="callout mt-6 text-2xl">

Testing it again in 2005 “**could have identified**” the mistake, says the SEC.

</div>

<div class="footline">[1] SEC, 2013, paragraphs 14 and 41. The old code was called Power Peg.</div>

<!--
- Changed code that nobody runs is fine for years. Then it isn't.
-->

---

# Three things Knight did not have

<ThreeGaps class="mt-3" />

<div class="footline">[1] SEC, 2013, paragraphs 14, 15 and 19.</div>

<!--
- The three steps are the plan for the lecture and for today's exercises.
-->

---

# You had your own Knight Capital on Friday

<FridayStrip />

<Discuss label="Hands up" class="mt-4">

Is your `main` broken right now? **How do you know?**

</Discuss>

<div class="footline">Any resemblance to your project group is a coincidence.</div>

<!--
- Two rules fix most of this: nobody pushes to main, and every change goes through a pull request.
-->

---

# Ten lines get a review. 5,000 get a thumbs up

<TwoReviews />

<div class="callout mt-5 text-xl">

One team flipped two variables in their training code. Accuracy stayed high. They found it because somebody was “**just curiously reading the code**” [2].

</div>

<div class="footline">Based on an old joke, usually credited to @iamdevloper, 2013. [2] Shankar et al., 2024, an interview study with ML engineers.</div>

<!--
- Step 1: small branches, small pull requests, one other person reads it.
-->

---

# A test: one thing that must stay true

<div class="grid grid-cols-[1.32fr_1fr] gap-6 mt-2">

```python
# tests/test_model.py
import torch
from my_project.model import MyAwesomeModel


def test_model():
    model = MyAwesomeModel()
    x = torch.randn(1, 3, 64, 64)     # one image
    assert model(x).shape == (1, 3)   # three scores
```

```text
my_project/
  src/
    my_project/
      data.py
      model.py
      train.py
  tests/
    test_data.py
    test_model.py
```

</div>

```text
$ uv run pytest tests/test_model.py
tests/test_model.py .                                                    [100%]
============================== 1 passed in 2.50s ==============================
```

<div class="grid grid-cols-3 gap-6 mt-5 text-xl">
<div class="col">

The name starts with **`test_`**

</div>
<div class="col">

It **asserts** something

</div>
<div class="col hl">

It runs **without you**

</div>
</div>

<div class="footline">Our run, with pytest 9.2. Shortened.</div>

---

# Passed, with 100% coverage. Do we ship it?

<div class="grid grid-cols-[1.28fr_1fr] gap-6">
<div>

```python
# data.py, used for training
CLASSES = ["paper", "rock", "scissors"]
```

```python
# predict.py, used by the app
CLASSES = ["rock", "paper", "scissors"]

def predict(model, image):
    """Which hand is this?"""
    model.eval()
    scores = model(image / 255)
    return CLASSES[scores.argmax()]
```

</div>
<div>

```python
# test_predict.py
def test_predict():
    image = torch.randint(
        0, 256, (1, 3, 64, 64))
    answer = predict(
        MyAwesomeModel(), image)
    assert answer in CLASSES
```

```text
1 passed
predict.py   5 stmts   0 miss   100%
```

</div>
</div>

<Discuss :min="2" class="mt-4">

Every line ran, and the test is green. **What will the first user complain about?**

</Discuss>

<div class="footline">We ran exactly this, with pytest and coverage. Output shortened.</div>

<!--
- If nobody sees it: compare the two lists of class names.
-->

---

# The app calls paper a rock

<div class="grid grid-cols-[1.25fr_1fr] gap-9 items-center mt-6">
<div>

<WrongNames />

<div class="text-2xl mt-6">

Accuracy falls from 85% to **41%**. No crash and no warning, and scissors still work.

</div>

</div>
<div>

<div class="text-2xl">

This test would have caught it:

</div>

```python
@pytest.mark.parametrize(
    "hand", ["paper", "rock", "scissors"])
def test_known_hands(hand):
    image = load(f"tests/{hand}.png")
    assert predict(model, image) == hand
```

<div class="callout mt-6 text-2xl">

Coverage tells you which lines **ran**. It does not know if the answer was **right**.

</div>

</div>
</div>

<div class="footline">Our measurement, mean of three trainings, 372 test images. Images: Laurence Moroney, CC BY 2.0 [3].</div>

---
clicks: 1
---

# In ML, the code is only one of the things that break

<TestMap />

<div class="footline">Redrawn from today’s unit testing module, after [4] Breck et al., <i>The ML Test Score</i>, 2017, and simplified.</div>

<!--
- You saw the parts that break on Tuesday. Now we add the tests.
- Data tests: Thursday's pandera checks are one kind. Today you write tests for data, model and training.
- Behaviour tests are the extra mile, and the next slide shows why they are worth it.
-->

---
clicks: 2
---

# Six bugs in our own model. Which ones crash?

<BugMatrix />

<div class="mt-4 text-xl">
<div v-if="$clicks === 0"><b>Vote with your fingers:</b> how many of these six give an error message?</div>
<div v-else-if="$clicks === 1"><b>None of them.</b> And one of them even makes the model better.</div>
<div v-else class="callout">Every bug was caught by just one kind of test, and <b>no kind caught them all</b>.</div>
</div>

<div class="footline">Our measurement, mean of three trainings; same result each time. Training test: learn 8 images by heart. Behaviour test: 30 known images, asked twice.</div>

<!--
- Without model.eval() you ask twice and get two answers. That is how the behaviour test sees it.
- 255: better on this test set, all three times. It breaks the day another program does divide by 255.
-->

---
clicks: 1
---

# How good is good enough to pass?

<WhereLine :shown="$clicks > 0" class="mt-4" />

<Discuss v-if="$clicks === 0" label="Fill in one number" class="mt-3">

`assert accuracy > ?` Too low, and bugs walk in. **Too high, and what happens?**

</Discuss>
<div v-else class="callout mt-3 text-xl">

A test that fails for no reason teaches everybody to ignore it. **That was e-mail number 98.**

</div>

<div class="footline">Our measurement: the 21 runs from the reproducibility lecture, plus two of the bugs you just saw.</div>

<!--
- The price of 60%: a real drop from 90 to 70 goes unnoticed. Fix the seed, or test one saved model, and you can be stricter.
-->

---

# How long until you find out?

<HowLong class="mt-1" />

<div class="callout mt-2 text-xl">

Do you remember to run the tests before each commit? **Let’s automate doing it instead.**

</div>

<div class="footline">Log scale. Ruff and pytest: our run on a small project. [5] TorchMetrics, one pull request. Monday: Friday 16:00 to Monday 09:00. [1] Knight Capital.</div>

<!--
- pre-commit is today's optional module: it runs the fast checks each time you type git commit.
-->

---
clicks: 4
---

# GitHub lends you a clean computer

<div class="grid grid-cols-[1.25fr_1fr] gap-8">

```yaml {all|1-5|9|11-16|17-18}
on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v7
    - uses: astral-sh/setup-uv@v10.4.2
      with:
        python-version: 3.12
    - name: Install dependencies
      run: uv sync --dev --locked
    - name: Test with pytest
      run: uv run pytest -v
```

<div class="notes">
<div :class="{ on: $clicks === 1 }"><b>When?</b> On each push and pull request to <code>main</code></div>
<div :class="{ on: $clicks === 2 }"><b>Where?</b> On a new, empty Linux machine, the <b>runner</b></div>
<div :class="{ on: $clicks === 3 }"><b>Build it from nothing.</b> Your laptop can’t help, so everything has to be in git</div>
<div :class="{ on: $clicks === 4 }"><b>Run the tests.</b> One failure, and you get a red cross</div>
</div>

</div>

<div class="footline">The workflow file of today’s exercises, slightly shortened. Free for public repositories.</div>

<!--
- Words for the exercises: a workflow has jobs, a job has steps, and a job runs on a runner. Jobs run in parallel.
-->

<style>
pre.shiki { font-size: 0.92rem !important; line-height: 1.42 !important; }
:deep(.slidev-code-dishonored) { opacity: 0.55 !important; }
.notes { display: grid; align-content: center; gap: 0.9rem; font-size: 1.25rem; line-height: 1.35; }
.notes > div { padding: 0.55rem 1rem; border-left: 4px solid var(--line); }
.notes > div.on { border-color: var(--accent); background: var(--surface); }
</style>

---

# One bug fix, 36 checks

<div class="grid grid-cols-[2.35fr_1fr] gap-7 items-center">

<CheckGantt />

<div class="text-xl">

**TorchMetrics**, a library I help to build.

AUROC said 0.69 where it should say 0.79.

<div class="big mt-5">85 min</div>

of checks, **finished in 8**, on Linux, Windows and macOS.

</div>
</div>

<div class="footline">[5] TorchMetrics, pull request 3654, November 2026. One bar is one check, one was skipped. Red: tests, on 3 systems and 4 Python versions.</div>

---
clicks: 1
---

# A warning is an e-mail. A rule is a locked door

<EmailOrDoor :fixed="$clicks > 0" />

<div class="mt-4 text-xl">

**Branch protection**, set up as a ruleset: tests must pass, one teammate approves, comments are answered. For everybody, **also at 23:55 on hand-in day**.

</div>

<div class="footline">[1] SEC, 2013, paragraph 19: the message text, the number and the time. Drawings, not screenshots.</div>

<!--
- You set this up today, and you can do the same in the project repository.
-->

---
clicks: 1
---

# The agents are here, and they want a green check

<div class="grid grid-cols-[1fr_1.1fr] gap-9 items-center">
<div class="text-xl">

Task: write `is_prime`. But somebody broke the test:

```python
assert not is_prime(7)
```

The agent is told: if the two disagree, **follow the task**. So it can only pass by cheating.

<div v-if="$clicks > 0">

The cheat, from the paper:

```python
if x == 7: return False
```

</div>

</div>
<div>
<Cheating :shown="$clicks > 0" />
</div>
</div>

<Discuss v-if="$clicks === 0" label="Hands up" class="mt-7">

Now GPT-5 gets 100 broken tests **from real projects**. How many does it “solve”?

</Discuss>
<Discuss v-else label="Think about your project" class="mt-5">

With more AI, teams deliver faster, but **less stably** [7]. Which tests should no agent be allowed to edit?

</Discuss>

<div class="footline">[6] Zhong et al., <i>ImpossibleBench</i>, 2025, Figure 1: tasks from real projects, models of 2025. On small, stand-alone tasks, GPT-5 cheats on 3%. [7] DORA, 2025.</div>

<!--
- The authors advise: hide the tests from the agent, or make them read-only.
- DORA asked nearly 5,000 people. Their advice is today's plan: strong tests, version control, fast feedback.
-->

---
clicks: 2
---

# Same machine, two new triggers

<div class="lede">

Continuous machine learning, or CML

</div>

<Triggers />

<div class="footline">An optional module today. In week 3, new data starts the same machine. Image count: today’s training set.</div>

---

# One lecture, one step up

<Ladder />

<div class="footline">[8] Microsoft, <i>MLOps maturity model</i>, read December 2026. Texts shortened by us. Real teams stand on several steps at once.</div>

---

# Today: earn the green check mark

<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>

<ol class="steps text-lg">
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/unittesting/">Unit testing</a></b><br />Tests for your data, your model and your training</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/github_actions/">GitHub Actions</a></b><br />Run them on every push, then lock <code>main</code></li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/pre_commit/">Pre-commit</a></b> (optional)<br />Fast checks, each time you commit</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/cml/">Continuous machine learning</a></b> (optional)<br />Let a workflow judge your data and your models</li>
</ol>

<div class="callout mt-3 text-xl">

Then **break something on purpose**. A test you have never seen fail is only a hope.

</div>

</div>
<LifecycleLoop :highlight="['Experiment', 'Train', 'Evaluate']" center="on every push" :size="370" />
</div>

---

# Sources

<div class="sources">

[1] U.S. Securities and Exchange Commission, [In the Matter of Knight Capital Americas LLC](https://www.sec.gov/litigation/admin/2013/34-70694.pdf), release 34-70694, 16 October 2013

[2] Shankar et al., [“We Have No Idea How Models will Behave in Production until Production”](https://arxiv.org/abs/2403.16795): How Engineers Operationalize Machine Learning, 2024

[3] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the [course mirror](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors), v1

[4] Breck et al., [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/), 2017

[5] TorchMetrics, [Fix binned ROC/AUROC curves missing the (0, 0) origin](https://github.com/Lightning-AI/torchmetrics/pull/3654), pull request 3654, merged 27 November 2026

[6] Zhong, Raghunathan & Carlini, [ImpossibleBench: Measuring LLMs’ Propensity of Exploiting Test Cases](https://arxiv.org/abs/2510.20270), 2025

[7] Google Cloud, [Announcing the 2025 DORA Report](https://cloud.google.com/blog/products/ai-machine-learning/announcing-the-2025-dora-report), 2025

[8] Microsoft, [MLOps maturity model](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/mlops-maturity-model), read December 2026

</div>
