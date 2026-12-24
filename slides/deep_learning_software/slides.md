---
theme: ../theme
title: Deep learning software
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: deep_learning_software
duration: 45min
layout: cover
---

# Deep learning software

From a bedroom to your laptop.

::figure::

<CoverScene />

---
clicks: 1
---

# Deep learning is old. Its software is not

<Timeline :step="$clicks" />

<div class="footline">[1] Goodfellow et al., <i>Deep Learning</i>, 2016, section 1.2: the three waves. [2] First papers and releases, listed under Sources.</div>

<!--
- Three waves, with quiet years in between. The ideas were mostly there by 1998.
- Click: what does the red list have that 1986 did not?
-->

---

# In 2012 the AlexNet paper crushed all competition in the ImageNet benchmark

<ImageNetChart class="mt-1" />

<div class="footline">Winning top-5 error, image classification. [3] Russakovsky et al., 2015: 2010–2014 and the human estimate. 2012 is the entry with extra training data (16.4% without).<br>[4] He et al., 2015. [5] Hu et al., 2017: 2016 and 2017.</div>

---

# The data center was a bedroom

<div class="grid grid-cols-[1.06fr_1fr] gap-8 items-center">
<GamingPC />
<div>

<div class="fact"><b>2</b> graphics cards in Alex Krizhevsky's bedroom, at his parents' house</div>
<div class="fact"><b>6</b> days for one training run, at most</div>
<div class="fact"><b>60</b> million parameters</div>

<blockquote class="mt-6!">

Ilya thought we should do it, Alex made it work, and I got the Nobel Prize.

</blockquote>

<div class="small">Geoffrey Hinton, on the AlexNet project</div>

</div>
</div>

<div class="footline">[6] Krizhevsky et al., 2012: "five to six days on two NVIDIA GTX 580 3GB GPUs". [7] Computer History Museum, 2025: the bedroom and the quote.</div>

<style>
.fact {
  display: flex;
  gap: 1rem;
  align-items: baseline;
  font-size: 1.4rem;
  line-height: 1.35;
}
.fact b {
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

# Since then

<SinceThen />

<div class="footline">Drawings are illustrations. [8] Papers and posts behind each example, listed under Sources. GPT-3 answers are verbatim. The agent's are not. Probably.</div>

---
clicks: 2
---

# The drivers of the revolution

<Drivers :step="$clicks" />

<Discuss :min="1" class="mt-10 text-2xl!">

Three of these are in every textbook. **Which two are missing?**

</Discuss>

<!--
- Hype first, then software. Today is about the last circle.
-->

---

# How much C++ and CUDA code was behind AlexNet?

<Quiz class="mt-4" :options="['86 lines', '860 lines', '8,600 lines', '86,000 lines']" :answer="2">

**8,612 lines**, without the two libraries it needs for matrices and convolutions. To train one network, they first had to write a framework. That includes 32 backward passes **by hand**. This is one:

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

<div class="footline">[9] AlexNet source code from 2012, released by the Computer History Museum and Google in 2025. Our count: all lines in <i>src/</i> and <i>include/</i>. Code shortened.</div>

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

# Today the network is 12 lines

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

The other 8,600 lines did not disappear. **Somebody else maintains them.**

</div>

</div>
<LinesOfCode />
</div>

<div class="footline">[9] AlexNet source code, 2012. [10] The single-GPU variant, as in <i>torchvision.models.alexnet</i>: 61,100,840 parameters.</div>

<style>
.tight {
  --slidev-code-font-size: 0.84rem;
}
.tight :deep(pre.shiki) {
  font-size: 0.84rem !important;
}
</style>

---

# Deep learning is just a lot of simple math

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

<Discuss :min="2">

This code was on this slide in 2024. **What is wrong with it?**

</Discuss>

<div v-click="1" class="mt-5">

It should be `self.weight.T`. AlexNet got that right in 2012.

It ran without an error, because my example passed in a gradient of the **wrong shape too**.

<div class="callout mt-4">

We do not want to deal with this ourselves ⚠️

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

# A lower barrier to entry lets more people in

<BarrierCurve :step="$clicks" />

<div v-click="3" class="under">

More people driving the technology forward. The price: you still have to **understand the layer below**.

</div>

<div class="footline">A sketch, not data. [11] Raff tried to reproduce 255 papers, had more luck with the GPU ones, and suspects PyTorch and TensorFlow are the reason (2019).</div>

<style>
.under {
  font-size: 1.2rem;
}
</style>

---

# How to make a modern DL framework: 1. Tensors

<div class="grid grid-cols-[128px_1fr] gap-8">
<Ingredients :on="1" />
<Tensors />
</div>

<div class="footline">Images: Rock-Paper-Scissors dataset, Laurence Moroney, CC BY 2.0 [12]. Loss and scores are made up.</div>

---
clicks: 2
---

# 2. Hardware: the same math, but how much faster?

<div class="grid grid-cols-[128px_1fr] gap-8">
<Ingredients :on="2" />
<div>

<MatmulSpeed :step="$clicks" />

<div v-click="2" class="mt-4">

A layer is a matrix product: here, a million sums that don't wait for each other. The same code runs on NVIDIA, AMD, Intel and Apple:

<div class="mt-3">

```python
device = torch.accelerator.current_accelerator(check_available=True) or "cpu"
```

</div>

</div>
</div>
</div>

<div class="footline">Our measurement: 1000 × 1000 float32, PyTorch 2.7, i7-7700HQ, GTX 1060. The Python time is extrapolated from 20 of the 1000 rows. [13] PyTorch docs, <i>torch.accelerator</i>.</div>

<!--
- Before the first click: how long does this take in plain Python? Then: and in PyTorch?
-->

---
clicks: 1
---

# 3. Autodiff: gradients you don't write yourself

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

# I delete one line of the training loop. What happens?

<div class="grid grid-cols-[1.25fr_1fr] gap-8 items-center">

```python {all|2}
for images, labels in train_loader:
    optimizer.zero_grad()      # ← this one
    loss = loss_fn(model(images), labels)
    loss.backward()
    optimizer.step()
```

<Discuss label="Hands up">

An **error**? **Slower** training? **No** difference?

</Discuss>

</div>

<div v-click="1" class="mt-2">
<LossCurves />
</div>

<div v-click="1" class="callout mt-1">

No error. No warning. It trains until the last epoch and learns **nothing**.

</div>

<div class="footline">Our run of today's Rock-Paper-Scissors baseline: 10 epochs, Adam, learning rate 0.001, accuracy on the test set. This morning's 89% was another run: on Wednesday you see why they differ.</div>

<!--
- Gradients add up instead of being replaced, so every step follows all the old batches.
- What happens without backward() or step() is in the knowledge check.
-->

---

# One recipe, three dialects

<div class="grid grid-cols-3 gap-6 dialects">
<div class="col hl">
<div class="logo"><logos-pytorch-icon /> <b>PyTorch</b> 2017</div>

```python
loss = loss_fn(w)
loss.backward()
w.grad
```

Object-oriented. The model owns its weights and their gradients.

</div>
<div class="col">
<div class="logo"><logos-tensorflow /> <b>TensorFlow</b> 2015</div>

```python
with tf.GradientTape() as t:
    loss = loss_fn(w)
t.gradient(loss, w)
```

Since 2026, Google only fixes **critical bugs** and updates dependencies [14].

</div>
<div class="col">
<div class="logo"><logos-jax /> <b>JAX</b> 2018</div>

```python
grad_fn = jax.grad(loss_fn)

grad_fn(w)
```

Functional. Give it a function, get back its derivative.

</div>
</div>

<div class="callout mt-9">

All three give you tensors, hardware acceleration and automatic differentiation.

</div>

<div class="footline">[2] Release years. [14] Google, <i>What's new in TensorFlow 2.22</i>, 9 December 2026.</div>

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
.logo b {
  color: var(--ink);
}
.logo svg {
  width: auto;
  height: 2rem;
}
</style>

---

# I highly recommend…

<LoveTriangle />

<div class="end">

Remember, it's not a competition. **If you have the time, learn the basics of them all** 🙂

</div>

<style>
.end {
  margin-top: 1rem;
  font-size: 1.45rem;
  text-align: center;
}
</style>

---

# …but in this course we use PyTorch

<FrameworkShare class="mt-2" />

<div class="callout mt-3">

It is the clear leader, it is what we use ourselves for research, and Hugging Face Transformers now supports **only** PyTorch [17].

</div>

<div class="footline">[15] Linux Foundation, <i>Shaping the Future of Generative AI</i>, 2024: 113 organizations building generative models. [16] ML Contests, 2025.<br>[17] Hugging Face, <i>Transformers v5</i>, 2025.</div>

---

# Installing PyTorch: ask for the small one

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

Every new environment, container and CI run installs it **again**.

</div>

<div class="mt-3">

Got an NVIDIA GPU? Let the [selector on pytorch.org](https://pytorch.org/get-started/locally/) pick your build.

</div>

</div>
</div>

<div class="footline">Our measurement: <i>uv pip install torch</i> on Linux, PyTorch 2.16, December 2026. Windows and macOS already get the CPU build from PyPI. [18] uv docs, <i>Using uv with PyTorch</i>.</div>

---
clicks: 1
---

# How much of a training script is about your model?

<ScriptMap :step="$clicks" />

<div class="footline">One bar per line: today's baseline, plus multi-GPU, mixed precision, logging and checkpointing written by hand. 8 of 44 lines are about rock, paper and scissors.</div>

<!--
- Let them guess a number first. The grey part is boilerplate: you copy it from project to project, bugs included.
-->

---

# Lightning: write your part, get the rest

<div class="grid grid-cols-[1fr_1.12fr] gap-6 pair">
<div>

### Plain PyTorch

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

### PyTorch Lightning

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

Nobody can forget `zero_grad()` in a loop they didn't write.

</div>

<div class="footline">[19] PyTorch Lightning docs, <i>LightningModule</i> and <i>Trainer</i>. The layers of the model are left out on the right.</div>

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

# Which one should you pick?

<FrameworkStack />

<div class="grid grid-cols-3 gap-6 mt-8">
<div class="col"><h3>Plain PyTorch</h3>To learn, or when the training loop itself is your project.</div>
<div class="col hl"><h3>Lightning</h3>Your own model, without the boilerplate. Our default.</div>
<div class="col"><h3>Hugging Face</h3>Fine-tuning a pretrained transformer.</div>
</div>

<div class="callout mt-6">

I recommend only using the high-level ones if you **understand the underlying framework**.

</div>

<div class="footline">[20] Keras, <i>Keras 3</i>: runs on JAX, TensorFlow and PyTorch.</div>

---

# Trends: compiled models and fewer bits

<div class="grid grid-cols-[1fr_1fr] gap-8 items-center">

```python
model = torch.compile(model)
```

One line, and PyTorch turns your Python into optimized kernels the first time it runs.

</div>

<BitLayout class="mt-6" />

<div class="mt-4">

**bfloat16** has the range of FP32 at half the memory. Both tricks come back in the scaling lecture.

</div>

<div class="footline">[21] PyTorch docs, <i>torch.compile</i> and <i>Automatic Mixed Precision package</i>.</div>

---

# Training a model is the easy part now

<div class="grid grid-cols-[1.1fr_1fr] gap-10 items-center">
<LifecycleLoop :highlight="['Train']" :size="400" center="the whole course" />
<div>

<div class="big">88%</div>

of surveyed organizations already use AI [22].

<div class="mt-6">

Every one of those models needs **data**, a **server** and somebody who **notices when it breaks**.

</div>

<div class="callout mt-6">

Today is one box. The next three weeks are the other seven.

</div>

</div>
</div>

<div class="footline">[22] Stanford HAI, <i>AI Index Report 2026</i>, Economy: AI in general in 2025, not only deep learning.</div>

---

# Today: teach a computer rock-paper-scissors

<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>

<ol class="steps">
<li><b>Refresh PyTorch</b> in six notebooks. The only ones in this course.</li>
<li><b>Build your baseline</b> as scripts: <code>data.py</code>, <code>model.py</code>, <code>main.py</code>. Goal: at least <b>80%</b> on the test set.</li>
<li><b>Move it to Lightning.</b> Optional, but I recommend it.</li>
</ol>

<div class="callout mt-5">

Have the baseline ready for the next session. **Everything we do later builds on it.**

</div>

<div class="mt-4">

[Deep Learning Software](https://skaftenicki.github.io/dtu_mlops/latest/s1_development_environment/deep_learning_software/) on the course page

</div>

</div>
<div>
<Hands />
<div class="mt-3">These hands are computer-generated. Later you test your model on photos of <b>your own</b>. Bets are open.</div>
</div>
</div>

<div class="footline">Images: Rock-Paper-Scissors dataset, Laurence Moroney, CC BY 2.0 [12].</div>

---

# Sources

<div class="sources two">

[1] Goodfellow, Bengio, Courville, [Deep Learning](https://www.deeplearningbook.org/contents/intro.html), 2016, section 1.2

[2] [McCulloch & Pitts 1943](https://doi.org/10.1007/BF02478259), [Rosenblatt 1958](https://doi.org/10.1037/h0042519), [Rumelhart et al. 1986](https://doi.org/10.1038/323533a0), [LeCun et al. 1998](https://doi.org/10.1109/5.726791), [Hinton et al. 2006](https://doi.org/10.1162/neco.2006.18.7.1527), [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762), [ChatGPT 2022](https://openai.com/index/chatgpt/); CUDA 2007 [7], [Theano 2010](https://doi.org/10.25080/Majora-92bf1922-003), [TensorFlow 2015](https://research.google/blog/tensorflow-googles-latest-machine-learning-system-open-sourced-for-everyone/), [PyTorch 2017](https://pytorch.org/blog/a-year-in/), [JAX 2018](https://github.com/jax-ml/jax)

[3] Russakovsky et al., [ImageNet Large Scale Visual Recognition Challenge](https://arxiv.org/abs/1409.0575), 2015

[4] He et al., [Deep Residual Learning](https://arxiv.org/abs/1512.03385), 2015

[5] Hu et al., [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507), 2017

[6] Krizhevsky et al., [ImageNet Classification with Deep CNNs](https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf), 2012

[7] Computer History Museum, [CHM Releases AlexNet Source Code](https://computerhistory.org/blog/chm-releases-alexnet-source-code/), 2025

[8] [U-Net](https://arxiv.org/abs/1505.04597), [AlphaGo](https://doi.org/10.1038/nature16961), [GPT-3 Turing test](https://lacker.io/ai/2020/07/06/giving-gpt-3-a-turing-test.html), [AlphaFold](https://doi.org/10.1038/s41586-021-03819-2), [Nobel Prize 2024](https://www.nobelprize.org/prizes/chemistry/2024/press-release/), [DALL·E 2](https://arxiv.org/abs/2204.06125), [Stack Overflow survey 2026](https://survey.stackoverflow.co/2026/ai)

[9] [AlexNet source code](https://github.com/computerhistory/AlexNet-Source-Code), 2012

[10] [torchvision, alexnet.py](https://github.com/pytorch/vision/blob/main/torchvision/models/alexnet.py)

[11] Raff, [Independently Reproducible ML Research](https://arxiv.org/abs/1909.06674), 2019

[12] [Rock-Paper-Scissors dataset](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors)

[13] PyTorch, [torch.accelerator](https://docs.pytorch.org/docs/stable/accelerator.html)

[14] Google, [What's new in TensorFlow 2.22](https://developers.googleblog.com/whats-new-in-tensorflow-222/), 2026

[15] Linux Foundation, [Shaping the Future of Generative AI](https://www.linuxfoundation.org/hubfs/LF%20Research/lfr_genai24_111924.pdf), 2024

[16] ML Contests, [State of ML Competitions 2025](https://mlcontests.com/state-of-machine-learning-competitions-2025/)

[17] Hugging Face, [Transformers v5](https://huggingface.co/blog/transformers-v5), 2025

[18] uv, [Using uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)

[19] PyTorch Lightning, [LightningModule](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html), [Trainer](https://lightning.ai/docs/pytorch/stable/common/trainer.html)

[20] Keras, [Keras 3](https://keras.io/keras_3/)

[21] PyTorch, [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html), [AMP](https://docs.pytorch.org/docs/stable/amp.html)

[22] Stanford HAI, [AI Index Report 2026](https://hai.stanford.edu/ai-index/2026-ai-index-report/economy)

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
