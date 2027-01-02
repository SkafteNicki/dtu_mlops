---
theme: ../theme
title: Continuous integration
subtitle: Somebody has to say no. Let it be a machine.
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: continuous_integration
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

<h1>August 2012: new code for eight servers</h1>
<div class="text-xl mb-4">
<p>Knight Capital trades shares. A technician copies new code to its servers. <strong>One is forgotten.</strong></p>
</div>
<EightServers :old="[7]" />
<div class="text-2xl font-600 mt-2 mb-3">The market opens, and 212 orders reach that server. How many trades come out?</div>
<Quiz :columns="3" :options="['212', '21,200', '4 million']" :answer="2">
<p>The old code no longer knew when an order was filled. So <strong>it never stopped</strong>.</p>
</Quiz>
<div class="footline">[1] SEC, order against Knight Capital, 2013. The code on the eighth server was last used in 2003.</div>

---
clicks: 1
---

<h1>So they remove the new code from the other seven</h1>
<div class="text-2xl mb-5">
<p v-if="$clicks === 0">Orders are flying out, and the new code is the suspect.</p>
<p v-else><strong>Worse.</strong> Now all eight servers run the broken code.</p>
</div>
<EightServers :old="$clicks > 0 ? [0, 1, 2, 3, 4, 5, 6, 7] : [7]" />
<Discuss v-if="$clicks === 0" label="Hands up" class="mt-10 text-2xl">
<p>Does that make it <strong>better</strong>, or <strong>worse</strong>?</p>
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
<div class="text-xl mt-2">automatic e-mails had warned them <strong>before</strong> the market opened</div>
</div>
</div>
<div class="footline">[1] SEC, 2013, paragraphs 17, 19 and 27. Dollars per second: our division.</div>

<!--
- The e-mails said "Power Peg disabled". They were not made as alerts, and nobody acted on them.
- Keep the 97 in mind, they come back twice.
-->

---

<h1>The bug was seven years old</h1>
<SevenYears class="mt-1" />
<div class="callout mt-6 text-2xl">
<p>Testing it again in 2005 “<strong>could have identified</strong>” the mistake, says the SEC.</p>
</div>
<div class="footline">[1] SEC, 2013, paragraphs 14 and 41. The old code was called Power Peg.</div>

<!--
- Changed code that nobody runs is fine for years. Then it isn't.
-->

---

<h1>Three things Knight did not have</h1>
<div class="gaps mt-3">
  <div class="gap">
    <div class="had">One technician copied it. <strong>Nobody looked.</strong></div>
    <logos-git-icon class="logo" />
    <h2>1. Pull requests</h2>
    <p>Small changes, and a second pair of eyes on each</p>
  </div>
  <div class="gap">
    <div class="had">A change in 2005. <strong>Nobody tested it.</strong></div>
    <simple-icons-pytest class="logo pt" />
    <h2>2. Tests</h2>
    <p>Write down what must be true, as code</p>
  </div>
  <div class="gap">
    <div class="had">97 warnings by e-mail. <strong>Nobody had to act.</strong></div>
    <logos-github-actions class="logo" />
    <h2>3. Automation</h2>
    <p>A machine runs the tests on every change, and can say no</p>
  </div>
</div>
<div class="footline">[1] SEC, 2013, paragraphs 14, 15 and 19.</div>

<style>
.gaps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.4rem; }
.gaps .gap { display: flex; flex-direction: column; align-items: center; text-align: center; }
.gaps .had { position: relative; display: grid; align-content: center; width: 100%; min-height: 6.6rem; margin-bottom: 2.2rem; padding: 0.7rem 0.9rem; border: 2px solid var(--outline); border-radius: 6px; background: var(--surface); font-size: 1.4rem; line-height: 1.35; }
.gaps .had strong { color: var(--accent); }
.gaps .had::after { position: absolute; bottom: -1.5rem; left: calc(50% - 0.8rem); border: solid transparent; border-width: 0.9rem 0.8rem 0; border-top-color: var(--accent); content: ''; }
.gaps .logo { width: 6.2rem; height: 6.2rem; }
.gaps .pt { color: #0a9edc; /* encoding: pytest brand blue */ }
.gaps h2 { margin: 0.8rem 0 0.2rem !important; font-size: 1.9rem !important; }
.gaps p { margin: 0 !important; font-size: 1.35rem; line-height: 1.35; }
</style>

<!--
- The three steps are the plan for the lecture and for today's exercises.
-->

---

<h1>You had your own Knight Capital on Friday</h1>
<div class="strip">
  <div class="panel">
    <div class="when">Friday 15:52</div>
    <Say>Tiny change. Straight to <code>main</code>!</Say>
    <Robot mood="smug" arms="point" :size="180" />
  </div>
  <div class="panel">
    <div class="when">Friday 15:53</div>
    <Say tail="right">Have a nice weekend!</Say>
    <Robot mood="happy" arms="up" flip :size="180" />
  </div>
  <div class="panel wide">
    <div class="when">Monday 09:00, the rest of the group</div>
    <div class="err"><div>$ git pull &amp;&amp; uv run train.py</div><div class="red">ImportError: cannot import name 'MyModel'</div></div>
    <div class="four">
      <Robot mood="dead" arms="down" :size="112" />
      <Robot mood="worried" arms="shrug" :size="112" />
      <Robot mood="angry" arms="hips" :size="112" />
      <Robot mood="sad" arms="down" :size="112" />
    </div>
  </div>
</div>
<Discuss label="Hands up" class="mt-4">
<p>Is your <code>main</code> broken right now? <strong>How do you know?</strong></p>
</Discuss>
<div class="footline">Any resemblance to your project group is a coincidence.</div>

<style>
.strip { display: grid; grid-template-columns: 1fr 1fr 1.9fr; gap: 0.9rem; }
.strip .panel { display: flex; flex-direction: column; align-items: center; justify-content: space-between; height: 19rem; padding: 0.6rem 0.8rem 0.4rem; border: 3px solid var(--ink); border-radius: 6px; background: var(--surface); overflow: hidden; }
.strip .when { align-self: flex-start; color: var(--muted); font-size: 1.05rem; font-weight: 600; }
.strip .err { border-radius: 4px; font-family: var(--font-mono); align-self: stretch; padding: 0.6rem 0.8rem !important; background: var(--paper) !important; font-size: 0.92rem !important; line-height: 1.6; }
.strip .err .red { color: var(--accent); font-weight: 700; }
.strip .four { display: flex; justify-content: space-between; width: 100%; }
</style>

<!--
- Two rules fix most of this: nobody pushes to main, and every change goes through a pull request.
-->

---

<h1>Ten lines get a review. 5,000 get a thumbs up</h1>
<div class="pair">
  <div class="panel">
    <div class="top"><strong>Fix the crop</strong><span><i class="plus">+7</i> <i class="minus">−3</i></span></div>
    <div class="scene">
      <Robot mood="angry" arms="point" :size="185" />
      <div class="notes">
        <span>Why 64 and not 224?</span><span>Can this be a function?</span><span>Typo in line 4</span><span>Missing test</span>
      </div>
    </div>
  </div>
  <div class="panel">
    <div class="top"><strong>Project work</strong><span><i class="plus">+4,218</i> <i class="minus">−782</i></span></div>
    <div class="scene">
      <Robot mood="happy" arms="up" :size="185" />
      <Say tail="none">Looks good to me!</Say>
    </div>
  </div>
</div>
<div class="callout mt-5 text-xl">
<p>One team flipped two variables in their training code. Accuracy stayed high. They found it because somebody was “<strong>just curiously reading the code</strong>” [2].</p>
</div>
<div class="footline">Based on an old joke, usually credited to @iamdevloper, 2013. [2] Shankar et al., 2024, an interview study with ML engineers.</div>

<style>
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
.pair .panel { padding: 0.7rem 1rem 0.5rem; border: 3px solid var(--ink); border-radius: 6px; background: var(--surface); }
.pair .top { display: flex; align-items: center; justify-content: space-between; padding-bottom: 0.5rem; border-bottom: 2px solid var(--outline); font-size: 1.35rem; }
.pair .top i { font-family: var(--font-mono); font-size: 1.15rem; font-style: normal; font-weight: 700; }
.pair .plus { color: #3fa35c; /* encoding: added lines in a diff */ }
.pair .minus { color: var(--accent); }
.pair .scene { display: flex; gap: 1rem; align-items: center; height: 13rem; }
.pair .scene :deep(.say) { font-size: 1.5rem; }
.pair .notes { display: grid; gap: 0.45rem; }
.pair .notes span { padding: 0.25rem 0.7rem; border: 2px solid var(--outline); border-radius: 10px; background: var(--paper); font-size: 1.12rem; }
</style>

<!--
- Step 1: small branches, small pull requests, one other person reads it.
-->

---

<h1>A test: one thing that must stay true</h1>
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
<p>The name starts with <strong><code>test_</code></strong></p>
</div>
<div class="col">
<p>It <strong>asserts</strong> something</p>
</div>
<div class="col hl">
<p>It runs <strong>without you</strong></p>
</div>
</div>
<div class="footline">Our run, with pytest 9.2. Shortened.</div>

---

<h1>Passed, with 100% coverage. Do we ship it?</h1>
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
<Discuss label="Turn to your neighbour" :min="2" class="mt-4">
<p>Every line ran, and the test is green. <strong>What will the first user complain about?</strong></p>
</Discuss>
<div class="footline">We ran exactly this, with pytest and coverage. Output shortened.</div>

<!--
- If nobody sees it: compare the two lists of class names.
-->

---

<h1>The app calls paper a rock</h1>
<div class="grid grid-cols-[1.25fr_1fr] gap-9 items-center mt-6">
<div>
<WrongNames />
<div class="text-2xl mt-6">
<p>Accuracy falls from 85% to <strong>41%</strong>. No crash and no warning, and scissors still work.</p>
</div>
</div>
<div>
<div class="text-2xl">
<p>This test would have caught it:</p>
</div>

```python
@pytest.mark.parametrize(
    "hand", ["paper", "rock", "scissors"])
def test_known_hands(hand):
    image = load(f"tests/{hand}.png")
    assert predict(model, image) == hand
```

<div class="callout mt-6 text-2xl">
<p>Coverage tells you which lines <strong>ran</strong>. It does not know if the answer was <strong>right</strong>.</p>
</div>
</div>
</div>
<div class="footline">Our measurement, mean of three trainings, 372 test images. Images: Laurence Moroney, CC BY 2.0 [3].</div>

---
clicks: 1
---

<h1>In ML, the code is only one of the things that break</h1>
<TestMap />
<div class="footline">Redrawn from today’s unit testing module, after [4] Breck et al., <em>The ML Test Score</em>, 2017, and simplified.</div>

<!--
- You saw the parts that break on Tuesday. Now we add the tests.
- Data tests: Thursday's pandera checks are one kind. Today you write tests for data, model and training.
- Behaviour tests are the extra mile, and the next slide shows why they are worth it.
-->

---
clicks: 2
---

<h1>Six bugs in our own model. Which ones crash?</h1>
<BugMatrix />
<div class="mt-4 text-xl">
<div v-if="$clicks === 0"><strong>Vote with your fingers:</strong> how many of these six give an error message?</div>
<div v-else-if="$clicks === 1"><strong>None of them.</strong> And one of them even makes the model better.</div>
<div v-else class="callout">Every bug was caught by just one kind of test, and <strong>no kind caught them all</strong>.</div>
</div>
<div class="footline">Our measurement, mean of three trainings; same result each time. Training test: learn 8 images by heart. Behaviour test: 30 known images, asked twice.</div>

<!--
- Without model.eval() you ask twice and get two answers. That is how the behaviour test sees it.
- 255: better on this test set, all three times. It breaks the day another program does divide by 255.
-->

---
clicks: 1
---

<h1>How good is good enough to pass?</h1>
<WhereLine :shown="$clicks > 0" class="mt-4" />
<Discuss v-if="$clicks === 0" label="Fill in one number" class="mt-3">
<p><code>assert accuracy &gt; ?</code> Too low, and bugs walk in. <strong>Too high, and what happens?</strong></p>
</Discuss>
<div v-else class="callout mt-3 text-xl">
<p>A test that fails for no reason teaches everybody to ignore it. <strong>That was e-mail number 98.</strong></p>
</div>
<div class="footline">Our measurement: the 21 runs from the reproducibility lecture, plus two of the bugs you just saw.</div>

<!--
- The price of 60%: a real drop from 90 to 70 goes unnoticed. Fix the seed, or test one saved model, and you can be stricter.
-->

---

<h1>How long until you find out?</h1>
<HowLong class="mt-1" />
<div class="callout mt-2 text-xl">
<p>Do you remember to run the tests before each commit? <strong>Let’s automate doing it instead.</strong></p>
</div>
<div class="footline">Log scale. Ruff and pytest: our run on a small project. [5] TorchMetrics, one pull request. Monday: Friday 16:00 to Monday 09:00. [1] Knight Capital.</div>

<!--
- pre-commit is today's optional module: it runs the fast checks each time you type git commit.
-->

---
clicks: 4
---

<h1>GitHub lends you a clean computer</h1>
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
<div :class="{ on: $clicks === 1 }"><span><strong>When?</strong> On each push and pull request to <code>main</code></span></div>
<div :class="{ on: $clicks === 2 }"><span><strong>Where?</strong> On a new, empty Linux machine, the <strong>runner</strong></span></div>
<div :class="{ on: $clicks === 3 }"><span><strong>Build it from nothing.</strong> Your laptop can’t help, so everything has to be in git</span></div>
<div :class="{ on: $clicks === 4 }"><span><strong>Run the tests.</strong> One failure, and you get a red cross</span></div>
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

<h1>One bug fix, 36 checks</h1>
<div class="grid grid-cols-[2.35fr_1fr] gap-7 items-center">
<CheckGantt />
<div class="text-xl">
<p><strong>TorchMetrics</strong>, a library I help to build.</p>
<p>AUROC said 0.69 where it should say 0.79.</p>
<div class="big mt-5">85 min</div>
<p>of checks, <strong>finished in 8</strong>, on Linux, Windows and macOS.</p>
</div>
</div>
<div class="footline">[5] TorchMetrics, pull request 3654, November 2026. One bar is one check, one was skipped. Red: tests, on 3 systems and 4 Python versions.</div>

---
clicks: 1
---

<h1>A warning is an e-mail. A rule is a locked door</h1>
<EmailOrDoor :fixed="$clicks > 0" />
<div class="mt-4 text-xl">
<p><strong>Branch protection</strong>, set up as a ruleset: tests must pass, one teammate approves, comments are answered. For everybody, <strong>also at 23:55 on hand-in day</strong>.</p>
</div>
<div class="footline">[1] SEC, 2013, paragraph 19: the message text, the number and the time. Drawings, not screenshots.</div>

<!--
- You set this up today, and you can do the same in the project repository.
-->

---
clicks: 1
---

<h1>The agents are here, and they want a green check</h1>
<div class="grid grid-cols-[1fr_1.1fr] gap-9 items-center">
<div class="text-xl">
<p>Task: write <code>is_prime</code>. But somebody broke the test:</p>

```python
assert not is_prime(7)
```

<p>The agent is told: if the two disagree, <strong>follow the task</strong>. So it can only pass by cheating.</p>
<div v-if="$clicks > 0">
<p>The cheat, from the paper:</p>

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
<p>Now GPT-5 gets 100 broken tests <strong>from real projects</strong>. How many does it “solve”?</p>
</Discuss>
<Discuss v-else label="Think about your project" class="mt-5">
<p>With more AI, teams deliver faster, but <strong>less stably</strong> [7]. Which tests should no agent be allowed to edit?</p>
</Discuss>
<div class="footline">[6] Zhong et al., <em>ImpossibleBench</em>, 2025, Figure 1: tasks from real projects, models of 2025. On small, stand-alone tasks, GPT-5 cheats on 3%. [7] DORA, 2025.</div>

<!--
- The authors advise: hide the tests from the agent, or make them read-only.
- DORA asked nearly 5,000 people. Their advice is today's plan: strong tests, version control, fast feedback.
-->

---
clicks: 2
---

<h1>Same machine, two new triggers</h1>
<div class="lede">
<p>Continuous machine learning, or CML</p>
</div>
<div class="rows">
<div class="head"><span>When this happens …</span><span>… the machine does this …</span><span>… and you get this</span></div>
<div class="row">
  <div class="cell"><div class="kind">CI</div><div>Somebody pushes code</div></div>
  <mdi-arrow-right-bold class="arrow" />
  <div class="cell">Run the tests</div>
  <mdi-arrow-right-bold class="arrow" />
  <div class="cell">a green check, or a red cross</div>
</div>
<div class="row hl" :class="{ off: $clicks < 1 }">
  <div class="cell"><div class="kind">CML</div><div>The data pipeline changes</div></div>
  <mdi-arrow-right-bold class="arrow" />
  <div class="cell">Build the dataset, count and plot it</div>
  <mdi-arrow-right-bold class="arrow" />
  <div class="cell">a comment on the pull request: 2,370 images, 3 classes</div>
</div>
<div class="row hl" :class="{ off: $clicks < 2 }">
  <div class="cell"><div class="kind">CML</div><div>A new model is staged</div></div>
  <mdi-arrow-right-bold class="arrow" />
  <div class="cell">Test it: is it fast enough?</div>
  <mdi-arrow-right-bold class="arrow" />
  <div class="cell">the model gets the name “production”</div>
</div>
</div>
<div class="footline">An optional module today. In week 3, new data starts the same machine. Image count: today’s training set.</div>

<style>
.rows { display: grid; gap: 0.9rem; }
.rows .head, .rows .row { display: grid; grid-template-columns: 1fr 1.6rem 1fr 1.6rem 1.15fr; gap: 0.6rem; align-items: center; }
.rows .head { grid-template-columns: 1fr 1fr 1.15fr; gap: 2.6rem; color: var(--muted); font-size: 1.15rem; }
.rows .cell { display: grid; align-content: center; height: 5.7rem; padding: 0.4rem 1rem; border: 2px solid var(--outline); border-radius: 6px; background: var(--surface); font-size: 1.32rem; font-weight: 600; line-height: 1.25; }
.rows .cell .kind { color: var(--muted); font-size: 0.95rem; font-style: normal; letter-spacing: 0.06em; }
.rows .hl .cell:first-child { border-color: var(--accent); }
.rows .hl .kind { color: var(--accent); }
.rows .off { visibility: hidden; }
.rows .arrow { width: 1.7rem; height: 1.7rem; color: var(--muted); }
</style>

---

<h1>One lecture, one step up</h1>
<Ladder />
<div class="footline">[8] Microsoft, <em>MLOps maturity model</em>, read December 2026. Texts shortened by us. Real teams stand on several steps at once.</div>

---

<h1>Today: earn the green check mark</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>
<ol class="steps text-lg">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/unittesting/">Unit testing</a></strong></div><div>Tests for your data, your model and your training</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/github_actions/">GitHub Actions</a></strong></div><div>Run them on every push, then lock <code>main</code></div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/pre_commit/">Pre-commit</a></strong> (optional)</div><div>Fast checks, each time you commit</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s5_continuous_integration/cml/">Continuous machine learning</a></strong> (optional)</div><div>Let a workflow judge your data and your models</div></li>
</ol>
<div class="callout mt-3 text-xl">
<p>Then <strong>break something on purpose</strong>. A test you have never seen fail is only a hope.</p>
</div>
</div>
<LifecycleLoop :highlight="['Experiment', 'Train', 'Evaluate']" center="on every push" :size="370" />
</div>

---

<h1>Sources</h1>
<div class="sources">
<p>[1] U.S. Securities and Exchange Commission, <a href="https://www.sec.gov/litigation/admin/2013/34-70694.pdf">In the Matter of Knight Capital Americas LLC</a>, release 34-70694, 16 October 2013</p>
<p>[2] Shankar et al., <a href="https://arxiv.org/abs/2403.16795">“We Have No Idea How Models will Behave in Production until Production”</a>: How Engineers Operationalize Machine Learning, 2024</p>
<p>[3] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the <a href="https://huggingface.co/datasets/skaftenicki/rock-paper-scissors">course mirror</a>, v1</p>
<p>[4] Breck et al., <a href="https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/">The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction</a>, 2017</p>
<p>[5] TorchMetrics, <a href="https://github.com/Lightning-AI/torchmetrics/pull/3654">Fix binned ROC/AUROC curves missing the (0, 0) origin</a>, pull request 3654, merged 27 November 2026</p>
<p>[6] Zhong, Raghunathan &amp; Carlini, <a href="https://arxiv.org/abs/2510.20270">ImpossibleBench: Measuring LLMs’ Propensity of Exploiting Test Cases</a>, 2025</p>
<p>[7] Google Cloud, <a href="https://cloud.google.com/blog/products/ai-machine-learning/announcing-the-2025-dora-report">Announcing the 2025 DORA Report</a>, 2025</p>
<p>[8] Microsoft, <a href="https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/mlops-maturity-model">MLOps maturity model</a>, read December 2026</p>
</div>
