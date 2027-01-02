---
theme: ../theme
title: Deep learning software
subtitle: From a bedroom to your laptop.
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: deep_learning_software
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

<h1>Deep learning is old. Its software is not</h1>
<Timeline :step="$clicks" />
<div class="footline">[1] Goodfellow et al., <em>Deep Learning</em>, 2016, section 1.2: the three waves. [2] First papers and releases, listed under Sources.</div>

<!--
- Three waves, with quiet years in between. The ideas were mostly there by 1998.
- Click: what does the red list have that 1986 did not?
-->

---

<h1>In 2012 the AlexNet paper crushed all competition in the ImageNet benchmark</h1>
<ImageNetChart class="mt-1" />
<div class="footline">Winning top-5 error, image classification. [3] Russakovsky et al., 2015: 2010–2014 and the human estimate. 2012 is the entry with extra training data (16.4% without).<br data-visual-line-break>[4] He et al., 2015. [5] Hu et al., 2017: 2016 and 2017.</div>

---

<h1>The data center was a bedroom</h1>
<div class="grid grid-cols-[1.06fr_1fr] gap-8 items-center">
<GamingPC />
<div>
<div class="fact"><span class="n">2</span><span>graphics cards in Alex Krizhevsky’s bedroom, at his parents’ house</span></div>
<div class="fact"><span class="n">6</span><span>days for one training run, at most</span></div>
<div class="fact"><span class="n">60</span><span>million parameters</span></div>
<blockquote class="mt-6!">
<p>Ilya thought we should do it, Alex made it work, and I got the Nobel Prize.</p>
</blockquote>
<div class="small">Geoffrey Hinton, on the AlexNet project</div>
</div>
</div>
<div class="footline">[6] Krizhevsky et al., 2012: “five to six days on two NVIDIA GTX 580 3GB GPUs”. [7] Computer History Museum, 2025: the bedroom and the quote.</div>

<style>
.fact {
  display: flex;
  gap: 1rem;
  align-items: baseline;
  font-size: 1.4rem;
  line-height: 1.35;
}
.fact .n {
  font-weight: 700;
  flex: none;
  width: 4.2rem;
  color: var(--accent);
  font-size: 3.6rem;
  line-height: 1.2;
  text-align: right;
}
</style>

<!--
- Two gaming cards beat every other entry, and most of those came from big vision labs.
- So everybody got a GPU. Then what stopped them? Hold that thought.
-->

---

<h1>Since then</h1>
<SinceThen />
<div class="footline">Drawings are illustrations. [8] Papers and posts behind each example, listed under Sources. GPT-3 answers are verbatim. The agent’s are not. Probably.</div>

---
clicks: 2
---

<h1>The drivers of the revolution</h1>
<Drivers :step="$clicks" />
<Discuss label="Turn to your neighbour" :min="1" class="mt-10 text-2xl!">
<p>Three of these are in every textbook. <strong>Which two are missing?</strong></p>
</Discuss>

<!--
- Hype first, then software. Today is about the last circle.
-->

---

<h1>How much C++ and CUDA code was behind AlexNet?</h1>
<Quiz class="mt-4" :options="['86 lines', '860 lines', '8,600 lines', '86,000 lines']" :answer="2">
<p><strong>8,612 lines</strong>, without the two libraries it needs for matrices and convolutions. To train one network, they first had to write a framework. That includes 32 backward passes <strong>by hand</strong>. This is one:</p>
</Quiz>
<div v-click="1" class="mt-4">

```cpp
void FCLayer::bpropActs(NVMatrix& v, int inpIdx, float scaleTargets) {
    NVMatrix& weights_T = _weights[inpIdx].getW().getTranspose();
    _prev[inpIdx]->getActsGrad().addProduct(v, weights_T, scaleTargets, 1);
    delete &weights_T;
}
```

</div>
<div class="footline">[9] AlexNet source code from 2012, released by the Computer History Museum and Google in 2025. Our count: all lines in <em>src/</em> and <em>include/</em>. Code shortened.</div>

<style>
:deep(.option) {
  padding: 0.8rem 1.2rem;
}
:deep(.why) {
  font-size: 1.15rem;
}
pre.shiki {
  font-size: 1rem !important;
}
</style>

---

<h1>Today the network is 12 lines</h1>
<div class="grid grid-cols-[1.75fr_1fr] gap-8 items-center">
<div class="tight">

```python
from torch import nn

alexnet = nn.Sequential(
    nn.Conv2d(3, 64, 11, 4, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
    nn.Conv2d(64, 192, 5, 1, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
    nn.Conv2d(192, 384, 3, 1, 1), nn.ReLU(),
    nn.Conv2d(384, 256, 3, 1, 1), nn.ReLU(),
    nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(3, 2),
    nn.Flatten(),
    nn.Dropout(), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(),
    nn.Dropout(), nn.Linear(4096, 4096), nn.ReLU(),
    nn.Linear(4096, 1000),
)
```

<div class="callout mt-5">
<p>The other 8,600 lines did not disappear. <strong>Somebody else maintains them.</strong></p>
</div>
</div>
<LinesOfCode />
</div>
<div class="footline">[9] AlexNet source code, 2012. [10] The single-GPU variant, as in <em>torchvision.models.alexnet</em>: 61,100,840 parameters.</div>

<style>
.tight {
  --slidev-code-font-size: 0.84rem;
}
.tight :deep(pre.shiki) {
  font-size: 0.84rem !important;
}
</style>

---

<h1>Deep learning is just a lot of simple math</h1>
<div class="grid grid-cols-[480px_1fr] gap-7">

```python {all|14}
class Linear:
    def __init__(self, n_in, n_out):
        self.weight = np.random.randn(n_in, n_out)
        self.bias = np.zeros(n_out)

    def __call__(self, x):
        self.x = x
        return x @ self.weight + self.bias

    def backward(self, grad):
        self.weight_grad = self.x.T @ grad
        self.bias_grad = grad.sum(axis=0)
        # the gradient for the layer before
        return grad @ self.weight
```

<div>
<Discuss label="Turn to your neighbour" :min="2">
<p>This code was on this slide in 2024. <strong>What is wrong with it?</strong></p>
</Discuss>
<div v-click="1" class="mt-5">
<p>It should be <code>self.weight.T</code>. AlexNet got that right in 2012.</p>
<p>It ran without an error, because my example passed in a gradient of the <strong>wrong shape too</strong>.</p>
<div class="callout mt-4">
<p>We do not want to deal with this ourselves ⚠️</p>
</div>
</div>
</div>
</div>

<style>
pre.shiki {
  line-height: 1.72 !important;
}
</style>

<!--
- Nobody complained. Not even NumPy. The weights just grew from 5x1 to 5x5 after one update.
- And this is one linear layer, on a CPU. The AlexNet code has 32 of these, for a GPU.
-->

---
clicks: 3
---

<h1>A lower barrier to entry lets more people in</h1>
<BarrierCurve :step="$clicks" />
<div v-click="3" class="under">
<p>More people driving the technology forward. The price: you still have to <strong>understand the layer below</strong>.</p>
</div>
<div class="footline">A sketch, not data. [11] Raff tried to reproduce 255 papers, had more luck with the GPU ones, and suspects PyTorch and TensorFlow are the reason (2019).</div>

<style>
.under {
  font-size: 1.2rem;
}
</style>

---

<h1>How to make a modern DL framework: 1. Tensors</h1>
<div class="grid grid-cols-[128px_1fr] gap-8">
<Ingredients :on="1" />
<Tensors />
</div>
<div class="footline">Images: Rock-Paper-Scissors dataset, Laurence Moroney, CC BY 2.0 [12]. Loss and scores are made up.</div>

---
clicks: 2
---

<h1>2. Hardware: the same math, but how much faster?</h1>
<div class="grid grid-cols-[128px_1fr] gap-8">
<Ingredients :on="2" />
<div>
<MatmulSpeed :step="$clicks" />
<div v-click="2" class="mt-4">
<p>A layer is a matrix product: here, a million sums that don’t wait for each other. The same code runs on NVIDIA, AMD, Intel and Apple:</p>
<div class="mt-3">

```python
device = torch.accelerator.current_accelerator(check_available=True) or "cpu"
```

</div>
</div>
</div>
</div>
<div class="footline">Our measurement: 1000 × 1000 float32, PyTorch 2.7, i7-7700HQ, GTX 1060. The Python time is extrapolated from 20 of the 1000 rows. [13] PyTorch docs, <em>torch.accelerator</em>.</div>

<!--
- Before the first click: how long does this take in plain Python? Then: and in PyTorch?
-->

---
clicks: 1
---

<h1>3. Autodiff: gradients you don’t write yourself</h1>
<div class="grid grid-cols-[128px_1fr] gap-8">
<Ingredients :on="3" />
<div>
<ComputeGraph :step="$clicks" />
<div class="mt-3">

```python {1-3|all}
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
loss = (2 * w + b - 5) ** 2   # x = 2, y = 5
loss.backward()
w.grad, b.grad   # (tensor(8.), tensor(4.))
```

</div>
</div>
</div>

<!--
- You write the forward pass. The framework records it and walks it backwards with the chain rule.
- This is the line that replaces 32 hand-written backward passes.
-->

---

<h1>I delete one line of the training loop. What happens?</h1>
<div class="grid grid-cols-[1.25fr_1fr] gap-8 items-center">

```python {all|2}
for images, labels in train_loader:
    optimizer.zero_grad()      # ← this one
    loss = loss_fn(model(images), labels)
    loss.backward()
    optimizer.step()
```

<Discuss label="Hands up">
<p>An <strong>error</strong>? <strong>Slower</strong> training? <strong>No</strong> difference?</p>
</Discuss>
</div>
<div v-click="1" class="mt-2">
<LossCurves />
</div>
<div v-click="1" class="callout mt-1">
<p>No error. No warning. It trains until the last epoch and learns <strong>nothing</strong>.</p>
</div>
<div class="footline">Our run of today’s Rock-Paper-Scissors baseline: 10 epochs, Adam, learning rate 0.001, accuracy on the test set. This morning’s 89% was another run: on Wednesday you see why they differ.</div>

<!--
- Gradients add up instead of being replaced, so every step follows all the old batches.
- What happens without backward() or step() is in the knowledge check.
-->

---

<h1>One recipe, three dialects</h1>
<div class="grid grid-cols-3 gap-6 dialects">
<div class="col hl">
<div class="logo"><logos-pytorch-icon /> <span class="n">PyTorch</span> <span>2017</span></div>

```python
loss = loss_fn(w)
loss.backward()
w.grad
```

<p>Object-oriented. The model owns its weights and their gradients.</p>
</div>
<div class="col">
<div class="logo"><logos-tensorflow /> <span class="n">TensorFlow</span> <span>2015</span></div>

```python
with tf.GradientTape() as t:
    loss = loss_fn(w)
t.gradient(loss, w)
```

<p>Since 2026, Google only fixes <strong>critical bugs</strong> and updates dependencies [14].</p>
</div>
<div class="col">
<div class="logo"><logos-jax /> <span class="n">JAX</span> <span>2018</span></div>

```python
grad_fn = jax.grad(loss_fn)

grad_fn(w)
```

<p>Functional. Give it a function, get back its derivative.</p>
</div>
</div>
<div class="callout mt-9">
<p>All three give you tensors, hardware acceleration and automatic differentiation.</p>
</div>
<div class="footline">[2] Release years. [14] Google, <em>What’s new in TensorFlow 2.22</em>, 9 December 2026.</div>

<style>
.dialects {
  margin-top: 1.4rem;
  font-size: 1.3rem;
}
.dialects :deep(pre.shiki) {
  padding: 1.1rem 0.75rem !important;
  font-size: 0.93rem !important;
  line-height: 1.8 !important;
}
.logo {
  display: flex;
  gap: 0.6rem;
  align-items: center;
  margin-bottom: 0.7rem;
  color: var(--muted);
  font-size: 1.55rem;
}
.logo .n {
  font-weight: 700;
  color: var(--ink);
}
.logo svg {
  width: auto;
  height: 2rem;
}
</style>

---

<h1>I highly recommend…</h1>
<LoveTriangle :lines="['You’re so intuitive.', 'Who is THIS?!', 'I have no side effects.']" />
<div class="end">
<p>Remember, it’s not a competition. <strong>If you have the time, learn the basics of them all</strong> 🙂</p>
</div>

<style>
.end {
  margin-top: 1rem;
  font-size: 1.45rem;
  text-align: center;
}
</style>

---

<h1>…but in this course we use PyTorch</h1>
<FrameworkShare class="mt-2" />
<div class="callout mt-3">
<p>It is the clear leader, it is what we use ourselves for research, and Hugging Face Transformers now supports <strong>only</strong> PyTorch [17].</p>
</div>
<div class="footline">[15] Linux Foundation, <em>Shaping the Future of Generative AI</em>, 2024: 113 organizations building generative models. [16] ML Contests, 2025.<br data-visual-line-break>[17] Hugging Face, <em>Transformers v5</em>, 2025.</div>

---

<h1>Installing PyTorch: ask for the small one</h1>
<div class="grid grid-cols-[1.08fr_1.2fr] gap-8 items-center">
<InstallSize />
<div>

```toml
# pyproject.toml
[tool.uv.sources]
torch = { index = "pytorch-cpu" }
torchvision = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

<div class="mt-4 text-xl">
<p>Every new environment, container and CI run installs it <strong>again</strong>.</p>
</div>
<div class="mt-3">
<p>Got an NVIDIA GPU? Let the <a href="https://pytorch.org/get-started/locally/">selector on pytorch.org</a> pick your build.</p>
</div>
</div>
</div>
<div class="footline">Our measurement: <em>uv pip install torch</em> on Linux, PyTorch 2.16, December 2026. Windows and macOS already get the CPU build from PyPI. [18] uv docs, <em>Using uv with PyTorch</em>.</div>

---
clicks: 1
---

<h1>How much of a training script is about your model?</h1>
<ScriptMap :step="$clicks" />
<div class="footline">One bar per line: today’s baseline, plus multi-GPU, mixed precision, logging and checkpointing written by hand. 8 of 44 lines are about rock, paper and scissors.</div>

<!--
- Let them guess a number first. The grey part is boilerplate: you copy it from project to project, bugs included.
-->

---

<h1>Lightning: write your part, get the rest</h1>
<div class="grid grid-cols-[1fr_1.12fr] gap-6 pair">
<div>
<h3>Plain PyTorch</h3>

```python
model = MyAwesomeModel().to(device)
optimizer = Adam(model.parameters())

for epoch in range(10):
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()

# TODO: logging, checkpoints,
# mixed precision, multi-GPU
```

</div>
<div>
<h3>PyTorch Lightning</h3>

```python
class MyAwesomeModel(LightningModule):
    def training_step(self, batch):
        images, labels = batch
        loss = loss_fn(self(images), labels)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        return Adam(self.parameters())

trainer = Trainer(
    max_epochs=10, devices="auto",
    precision="bf16-mixed",
)
trainer.fit(MyAwesomeModel(), loader)
```

</div>
</div>
<div v-click class="under">
<p>Nobody can forget <code>zero_grad()</code> in a loop they didn’t write.</p>
</div>
<div class="footline">[19] PyTorch Lightning docs, <em>LightningModule</em> and <em>Trainer</em>. The layers of the model are left out on the right.</div>

<style>
.pair :deep(pre.shiki) {
  padding: 0.6rem 0.8rem !important;
  font-size: 0.86rem !important;
  line-height: 1.5 !important;
}
.under {
  margin-top: 0.7rem;
  font-size: 1.2rem;
}
</style>

---

<h1>Which one should you pick?</h1>
<FrameworkStack />
<div class="grid grid-cols-3 gap-6 mt-8">
<div class="col"><h3>Plain PyTorch</h3><span>To learn, or when the training loop itself is your project.</span></div>
<div class="col hl"><h3>Lightning</h3><span>Your own model, without the boilerplate. Our default.</span></div>
<div class="col"><h3>Hugging Face</h3><span>Fine-tuning a pretrained transformer.</span></div>
</div>
<div class="callout mt-6">
<p>I recommend only using the high-level ones if you <strong>understand the underlying framework</strong>.</p>
</div>
<div class="footline">[20] Keras, <em>Keras 3</em>: runs on JAX, TensorFlow and PyTorch.</div>

---

<h1>Trends: compiled models and fewer bits</h1>
<div class="grid grid-cols-[1fr_1fr] gap-8 items-center">

```python
model = torch.compile(model)
```

<p>One line, and PyTorch turns your Python into optimized kernels the first time it runs.</p>
</div>
<BitLayout class="mt-6" />
<div class="mt-4">
<p><strong>bfloat16</strong> has the range of FP32 at half the memory. Both tricks come back in the scaling lecture.</p>
</div>
<div class="footline">[21] PyTorch docs, <em>torch.compile</em> and <em>Automatic Mixed Precision package</em>.</div>

---

<h1>Training a model is the easy part now</h1>
<div class="grid grid-cols-[1.1fr_1fr] gap-10 items-center">
<LifecycleLoop :highlight="['Train']" :size="400" center="the whole course" />
<div>
<div class="big">88%</div>
<p>of surveyed organizations already use AI [22].</p>
<div class="mt-6">
<p>Every one of those models needs <strong>data</strong>, a <strong>server</strong> and somebody who <strong>notices when it breaks</strong>.</p>
</div>
<div class="callout mt-6">
<p>Today is one box. The next three weeks are the other seven.</p>
</div>
</div>
</div>
<div class="footline">[22] Stanford HAI, <em>AI Index Report 2026</em>, Economy: AI in general in 2025, not only deep learning.</div>

---

<h1>Today: teach a computer rock-paper-scissors</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>
<ol class="steps">
<li><strong>Refresh PyTorch</strong> in six notebooks. The only ones in this course.</li>
<li><strong>Build your baseline</strong> as scripts: <code>data.py</code>, <code>model.py</code>, <code>main.py</code>. Goal: at least <strong>80%</strong> on the test set.</li>
<li><strong>Move it to Lightning.</strong> Optional, but I recommend it.</li>
</ol>
<div class="callout mt-5">
<p>Have the baseline ready for the next session. <strong>Everything we do later builds on it.</strong></p>
</div>
<div class="mt-4">
<p><a href="https://skaftenicki.github.io/dtu_mlops/latest/s1_development_environment/deep_learning_software/">Deep Learning Software</a> on the course page</p>
</div>
</div>
<div>
<Hands />
<div class="mt-3">These hands are computer-generated. Later you test your model on photos of <strong>your own</strong>. Bets are open.</div>
</div>
</div>
<div class="footline">Images: Rock-Paper-Scissors dataset, Laurence Moroney, CC BY 2.0 [12].</div>

---

<h1>Sources</h1>
<div class="sources two">
<p>[1] Goodfellow, Bengio, Courville, <a href="https://www.deeplearningbook.org/contents/intro.html">Deep Learning</a>, 2016, section 1.2</p>
<p>[2] <a href="https://doi.org/10.1007/BF02478259">McCulloch &amp; Pitts 1943</a>, <a href="https://doi.org/10.1037/h0042519">Rosenblatt 1958</a>, <a href="https://doi.org/10.1038/323533a0">Rumelhart et al. 1986</a>, <a href="https://doi.org/10.1109/5.726791">LeCun et al. 1998</a>, <a href="https://doi.org/10.1162/neco.2006.18.7.1527">Hinton et al. 2006</a>, <a href="https://arxiv.org/abs/1706.03762">Vaswani et al. 2017</a>, <a href="https://openai.com/index/chatgpt/">ChatGPT 2022</a>; CUDA 2007 [7], <a href="https://doi.org/10.25080/Majora-92bf1922-003">Theano 2010</a>, <a href="https://research.google/blog/tensorflow-googles-latest-machine-learning-system-open-sourced-for-everyone/">TensorFlow 2015</a>, <a href="https://pytorch.org/blog/a-year-in/">PyTorch 2017</a>, <a href="https://github.com/jax-ml/jax">JAX 2018</a></p>
<p>[3] Russakovsky et al., <a href="https://arxiv.org/abs/1409.0575">ImageNet Large Scale Visual Recognition Challenge</a>, 2015</p>
<p>[4] He et al., <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning</a>, 2015</p>
<p>[5] Hu et al., <a href="https://arxiv.org/abs/1709.01507">Squeeze-and-Excitation Networks</a>, 2017</p>
<p>[6] Krizhevsky et al., <a href="https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf">ImageNet Classification with Deep CNNs</a>, 2012</p>
<p>[7] Computer History Museum, <a href="https://computerhistory.org/blog/chm-releases-alexnet-source-code/">CHM Releases AlexNet Source Code</a>, 2025</p>
<p>[8] <a href="https://arxiv.org/abs/1505.04597">U-Net</a>, <a href="https://doi.org/10.1038/nature16961">AlphaGo</a>, <a href="https://lacker.io/ai/2020/07/06/giving-gpt-3-a-turing-test.html">GPT-3 Turing test</a>, <a href="https://doi.org/10.1038/s41586-021-03819-2">AlphaFold</a>, <a href="https://www.nobelprize.org/prizes/chemistry/2024/press-release/">Nobel Prize 2024</a>, <a href="https://arxiv.org/abs/2204.06125">DALL·E 2</a>, <a href="https://survey.stackoverflow.co/2026/ai">Stack Overflow survey 2026</a></p>
<p>[9] <a href="https://github.com/computerhistory/AlexNet-Source-Code">AlexNet source code</a>, 2012</p>
<p>[10] <a href="https://github.com/pytorch/vision/blob/main/torchvision/models/alexnet.py">torchvision, alexnet.py</a></p>
<p>[11] Raff, <a href="https://arxiv.org/abs/1909.06674">Independently Reproducible ML Research</a>, 2019</p>
<p>[12] <a href="https://huggingface.co/datasets/skaftenicki/rock-paper-scissors">Rock-Paper-Scissors dataset</a></p>
<p>[13] PyTorch, <a href="https://docs.pytorch.org/docs/stable/accelerator.html">torch.accelerator</a></p>
<p>[14] Google, <a href="https://developers.googleblog.com/whats-new-in-tensorflow-222/">What’s new in TensorFlow 2.22</a>, 2026</p>
<p>[15] Linux Foundation, <a href="https://www.linuxfoundation.org/hubfs/LF%20Research/lfr_genai24_111924.pdf">Shaping the Future of Generative AI</a>, 2024</p>
<p>[16] ML Contests, <a href="https://mlcontests.com/state-of-machine-learning-competitions-2025/">State of ML Competitions 2025</a></p>
<p>[17] Hugging Face, <a href="https://huggingface.co/blog/transformers-v5">Transformers v5</a>, 2025</p>
<p>[18] uv, <a href="https://docs.astral.sh/uv/guides/integration/pytorch/">Using uv with PyTorch</a></p>
<p>[19] PyTorch Lightning, <a href="https://lightning.ai/docs/pytorch/stable/common/lightning_module.html">LightningModule</a>, <a href="https://lightning.ai/docs/pytorch/stable/common/trainer.html">Trainer</a></p>
<p>[20] Keras, <a href="https://keras.io/keras_3/">Keras 3</a></p>
<p>[21] PyTorch, <a href="https://docs.pytorch.org/docs/stable/generated/torch.compile.html">torch.compile</a>, <a href="https://docs.pytorch.org/docs/stable/amp.html">AMP</a></p>
<p>[22] Stanford HAI, <a href="https://hai.stanford.edu/ai-index/2026-ai-index-report/economy">AI Index Report 2026</a></p>
</div>

<style>
.two {
  columns: 2;
  column-gap: 2.2rem;
  font-size: 0.93rem;
}
.two p {
  break-inside: avoid;
}
</style>
