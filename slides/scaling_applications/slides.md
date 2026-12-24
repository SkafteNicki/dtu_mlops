---
theme: ../theme
title: Scalable applications
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: scaling_applications
duration: 45min
layout: cover
---

# Scalable applications

What is slow, and what does it cost to make it fast?

::figure::

<CoverScene />

---

# GTA Online needed six minutes to start. Why?

<div class="grid grid-cols-[1.12fr_1fr] gap-8 items-center mb-6">
<Loading />
<div class="text-2xl">

Players waited for **seven years**. It must be the network, they said, or it is simply a very advanced game.

In 2021 one of them, t0st, had enough and **measured** it.

</div>
</div>

<Quiz :columns="3" :options="['Drawing the city', 'Finding other players', 'Reading a price list']" :answer="2">

And not even a long one. It took **four of the six minutes**.

</Quiz>

<div class="footline">[1] t0st, <i>How I cut GTA Online loading times by 70%</i>, 2021. The loading screen is our drawing.</div>

---

# It was reading a price list

<PriceList class="mt-2" />

<div class="grid grid-cols-[1.25fr_1fr] gap-8 mt-5 text-xl items-center">
<div>

A text file with **63,000 things to buy**. For every single one, the game first counted all the letters that were left in the file.

</div>
<div class="callout">

Rockstar shipped the fix 16 days later, and sent t0st **$10,000**.

</div>
</div>

<div class="footline">[1] t0st, 2021, measured on their own computer. The second bug: every new item was compared with all items before it, about 2 billion checks.</div>

<!--
- The tool was a free profiler for Windows that had not been updated in ten years.
-->

---
layout: quote
---

> We should forget about small efficiencies, say about 97% of the time: premature optimization is the root of all evil. **Yet we should not pass up our opportunities in that critical 3%.**

<div class="mt-4 pl-8 text-xl text-muted">Donald Knuth, 1974. Most people stop after the first sentence.</div>

<div class="callout mt-10 text-2xl">

First a system that **works**. Then find the 3%.

</div>

<div class="footline">[2] Knuth, <i>Structured Programming with go to Statements</i>, ACM Computing Surveys, 1974.</div>

---
clicks: 1
---

# Your training script from Day 1. How busy is the GPU?

<GpuBusy :shown="$clicks > 0" class="mt-3" />

<Discuss v-if="$clicks === 0" label="With your fingers, on three" class="mt-6">

0 fingers: it sleeps. 10 fingers: it never stops. **How many?**

</Discuss>
<div v-else class="grid grid-cols-[auto_1fr] gap-8 mt-6 items-center">
<div class="big">20%</div>
<div class="text-2xl">

**Two fingers.** It waits 27 ms for 32 photos, then works for 8. On a rented GPU you pay for all 35.

</div>
</div>

<div class="footline">Our measurement: the Day 1 solution on our laptop (4 cores, GTX 1060). A real trace: the first 14 batches of an epoch.</div>

---

# How do I know if I am bottlenecked?

<Utilization>

```bash
uv run python -m cProfile -s cumtime train.py
```

```text
ncalls  cumtime  function
    75     5.16  fetch
  2370     5.11  __getitem__
  2370     2.03  rotate
  2370     1.99  change the colours
    75     0.16  backward
    75     0.09  forward
```

<div class="callout mt-3 text-xl">

One epoch: 5.9 seconds. Getting the photos ready: **5.2**.

</div>

</Utilization>

<div class="footline">Our runs. cProfile makes the epoch twice as slow, and does not see the work on the GPU, so the last two rows look too short. torch.profiler sees it.</div>

---
clicks: 1
---

# Would a faster GPU help?

<FasterCar class="mt-4" />

<div v-if="$clicks === 0" class="mt-6">
<Discuss :min="1">

One epoch takes 2.8 seconds. You buy a GPU that is **infinitely fast**. How long now?

</Discuss>
</div>
<div v-else class="grid grid-cols-[auto_1fr] gap-8 mt-6 items-center">
<div class="big">2.2 s</div>
<div class="text-2xl">

You still wait for the tractor. The slowest part decides, **so speed up the tractor**.

</div>
</div>

<div class="footline"><span v-if="$clicks > 0">Our measurement: a fifth of the epoch is GPU work, and only that part disappears. The rule has a name, Amdahl’s law.</span></div>

---
clicks: 1
---

# Hire help for the tractor

<div class="grid grid-cols-[1fr_1.05fr] gap-9 items-center">
<div>

```python
DataLoader(train_set, batch_size=32,
           num_workers=4)
```

<div class="mt-4 text-xl">

A **worker** is an extra process. It gets the next photos ready while the GPU trains on the last ones.

</div>

<Discuss v-if="$clicks === 0" label="Guess" class="mt-5">

2.8 seconds without help. **How long with 4 workers?** And with 8?

</Discuss>
<div v-else class="callout mt-5 text-xl">

One argument, **3× faster**. Eight only get in each other’s way: this laptop has four cores.

</div>

</div>
<WorkerBars :values="[2.8, 2.3, 1.4, 0.9, 1.7]" :hide="$clicks === 0" :best="3" />
</div>

<div class="footline">Our measurement: seconds per epoch, Day 1 script, 2,370 photos. The fastest of at least four epochs.</div>

---

# Hire help for a job that is already done

<div class="grid grid-cols-[1.12fr_1fr] gap-10 items-center">
<div>
<WorkerBars :values="[0.6, 0.8, 0.9, 1.0, 0.9]" :best="0" />

<div class="mt-2 text-xl">

Same script, but nobody flips or rotates the photos. They lie ready in memory.

</div>
</div>
<div>
<Balance />

<div class="callout mt-4 text-xl">

Distributed computation is not always beneficial, it’s a **trade-off**.

</div>
</div>
</div>

<div class="footline">Our measurement: seconds per epoch. Every batch now has to travel from a worker to the main process.</div>

---
clicks: 1
---

# Half the bits. How much faster?

<div class="grid grid-cols-[1.12fr_1fr] gap-9 items-center">
<div>

<div v-if="$clicks === 0" class="text-xl">

Remember these from Day 1? We train a ResNet-18 with each of them, on one old GPU.

<Discuss label="Hands up" class="mt-5">

**One of them is far behind. Which one?**

</Discuss>
</div>
<div v-else>

```python
scaler = torch.amp.GradScaler("cuda")

with torch.autocast("cuda", torch.float16):
    loss = loss_fn(model(x), y)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

<div class="mt-3 text-xl">

FP16 rounds a gradient of 0.00000001 to **zero**. The scaler multiplies it first. bfloat16 doesn’t need that.

</div>
</div>

</div>
<Formats :shown="$clicks > 0" />
</div>

<BitRows v-if="$clicks === 0" class="mt-6" />
<div v-else class="callout mt-4 text-xl">

Our card is from 2016. FP16 saves a third of the memory but no time, and bfloat16 is only **imitated in software**. Newer cards have special parts for 16 bits: **1.5 to 5.5× faster**.

</div>

<div class="footline">Our measurement: batches of 32, GTX 1060. Memory: 0.8 GB with FP32, 0.5 GB with FP16. [9] PyTorch docs. [10] Huang et al., 2020: on V100 cards.</div>

---

# Remember to compile your model

```python
model = torch.compile(model)   # reads your Python, writes faster code
```

<CompileCards class="mt-6" />

<div class="callout mt-5 text-2xl">

One line to try, one line to delete. On a data-center GPU it usually pays: 163 open-source models trained **43% faster** on average.

</div>

<div class="footline">Our measurements: 4 cores. The first call compiles, so never time that one. [9] PyTorch 2.0, 2022: NVIDIA A100.</div>

---
clicks: 2
---

# How many browser tabs does your row have open?

<TabRow :step="$clicks" class="mt-2" />

<div class="mt-4">
<Discuss label="Row against row · 1 min">

Find **the average** of your row. At the end **everybody in the row** knows it. You only talk to the person next to you.

</Discuss>
</div>

<!--
- Let them do it before you click. Ask the fastest and the slowest row how they did it.
- Usual answers: one person counts for all (a parameter server), or a sum goes down the row and the average comes back.
- Somebody was looking for a pen? The whole row waited. GPUs have that problem too.
-->

---

# You just did an all-reduce

<Replicas />

<div class="grid grid-cols-2 gap-8 mt-3 text-xl">
<div>

You are a GPU, your tabs are your **gradient**. All get the same average, so all copies stay the same.

</div>
<div class="callout">

**Distributed data parallel**: more photos per step, and only the gradients travel.

</div>
</div>

<div class="footline">Made-up gradients, one weight. [3] Li et al., 2020. Real GPUs often use a ring: all of them talk at the same time, each with a piece.</div>

---

# 256 GPUs. How many times faster than one?

<div class="relative">
<Quiz :columns="3" :options="['256×', '230×', '128×']" :answer="[2]">

<ManyGpus class="mt-1" />

<div class="mt-4 text-xl">

Same model, ResNet-50, in both papers. The rest is **talking, and waiting for the slowest one**.

</div>

</Quiz>

<GpuGrid v-if="$clicks === 0" class="absolute left-0 -bottom-5" />
</div>

<div class="footline"><span v-if="$clicks > 0">[3] Li et al., <i>PyTorch Distributed</i>, 2020: one step took twice as long on 256 GPUs. [4] Goyal et al., 2017: from 29 hours to 1 hour.</span></div>

---

# 16,000 GPUs. Something breaks every 3 hours

<Failures class="mt-3" />

<div class="grid grid-cols-[1fr_1.1fr] gap-8 mt-6 items-center">
<div class="text-2xl">

Meta, training Llama 3: **54 days, 419 stops** that nobody had planned. One broken GPU can stop all the others.

</div>
<div class="callout text-2xl">

Save **checkpoints**. Also on your one GPU, also tonight.

</div>
</div>

<div class="footline">[5] Llama team, <i>The Llama 3 Herd of Models</i>, 2024, section 3.3.4. One cross per stop, spread evenly here. 47 planned stops not shown.</div>

---

# Please don’t write this yourself

<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-start mt-2" style="--slidev-code-font-size: 1.12rem">
<div>

```python
# the model fits on one GPU
Trainer(devices=4, strategy="ddp")

# it does not fit
Trainer(devices=4, strategy="fsdp",
        precision="16-mixed")
```

<div class="mt-6 text-2xl">

Instead use any high-level framework. This one is Lightning. In Hugging Face it is `Trainer` or Accelerate.

</div>

</div>
<div class="text-xl">

<div class="col">

## Data parallel

Copy the model, split the photos. **Start here.**

</div>
<div class="col mt-5">

## Sharded

Split the photos **and** the weights. A lot more talking.

</div>
<div class="col hl mt-5">

## Split the model by hand

Just don’t.

</div>

</div>
</div>

<div class="footline">[6] Lightning documentation. In plain PyTorch: DistributedDataParallel or fully_shard, started with torchrun. Today’s exercises show the first one.</div>

---
clicks: 1
---

# What about inference?

<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-center">
<TrainOnce :shown="$clicks > 0" />
<div class="text-2xl">
<div v-if="$clicks === 0">

You train **once**. Then you answer photo after photo.

When has answering cost more time than training?

</div>
<div v-else>

A popular app gets there before lunch.

Then a millisecond per answer is worth more than an hour of training.

</div>
</div>
</div>

<Quiz v-if="$clicks === 0" class="mt-7" :columns="3" :options="['200 photos', '16,500 photos', '2 million photos']" :answer="1" />
<div v-else class="callout mt-7 text-2xl">

One trick you know from last week: fill **the bus**. One you can guess: don’t answer the same photo twice (**caching**). Two more are next.

</div>

<div class="footline">Our measurements on one laptop: 10 epochs of the Day 1 script; one photo through the same model in PyTorch, on the CPU. New model version? Empty the cache.</div>

---
clicks: 1
---

# How few bits before you can’t see the scissors?

<Bits :shown="$clicks > 0" />

<div v-if="$clicks === 0" class="mt-5">
<Discuss label="Show me with your fingers">

Now round the **weights of our model** like this. At how many bits does **the model** get lost?

</Discuss>
</div>
<div v-else class="grid grid-cols-2 gap-8 mt-4 text-xl">
<div>

**Quantization.** Fewer digits per weight, and the model hardly notices. Until 3 bits: then every hand is paper, **and it is 100% sure**.

</div>
<div class="callout">

So stop at **8 bits**. ResNet-18 gets **4× smaller** and answers **2× faster**. Price: check the accuracy again.

</div>
</div>

<div class="footline">Our model (89% on 372 test images), one scale per layer.<span v-if="$clicks > 0"> Two other seeds got lost at 4 and at 3 bits. Speed: ONNX Runtime again, 23 ms and 11 ms.</span></div>

---
clicks: 2
---

# Set 80% of the model to zero

<ScaleStrip :step="$clicks" />

<div v-if="$clicks < 2" class="mt-5 text-2xl">

**Pruning**: set the weights that matter least to zero. It still gets 85% right. <span v-if="$clicks === 1">**Why is the file not smaller?**</span>

</div>
<div v-else class="mt-5 text-xl callout">

A zero takes as much room as any other number. And for every weight you keep, you now also store **where it was**: up to 32 bytes of address for 4 bytes of weight.

</div>

<div class="footline">Our model, files saved with torch.save. Not faster either: the hardware multiplies the zeros too. At 95% zeros, the sparse file does get smaller: 171 kB.</div>

---

# Our own price list

<OurPrices :items="[
  ['Data', 'Open the photos once', '5× faster', 'Some memory'],
  ['Data', 'Hire workers', '3× faster', 'One argument'],
  ['GPU', 'Half the bits', 'up to 5.5× faster [10]', 'Six lines of code'],
  ['Answers', 'Compile the model', '3× faster, or 15% slower', 'A slow first call'],
  ['Answers', 'Round the weights to 8 bits', '2× faster', 'One accuracy check'],
  ['Answers', 'Teach a smaller model (distillation)', '1.6× faster [7]', 'One more training'],
  ['Everything', 'More GPUs', 'Never quite N×', 'Money, by the hour'],
]" />

<div class="mt-4 text-xl callout">

Only seven items, so you can read it faster than GTA. **Start at the top.**

</div>

<div class="footline">Ours, except [7] and [10]. First row: 15.3 seconds per epoch if we open every file again, 2.8 from memory. [7] DistilBERT keeps 97% of BERT’s score.</div>

---

# Too lazy to try them all? Hire a night shift

<NightShift class="mt-2" />

<div class="grid grid-cols-[1.15fr_1fr] gap-8 mt-3 text-xl items-center">
<div>

Andrej Karpathy let a coding agent loose on a training script. After two rounds it needs **1.65 hours** instead of **2.02**.

</div>
<div class="callout">

It improves **the number you gave it**, nothing else. Keep the test set out of reach.

</div>
</div>

<div class="footline">[8] autoresearch and nanochat, March 2026: hours to train a model as good as GPT-2, on 8 GPUs. The README tells you to turn all permissions off: use a sandbox.</div>

<!--
- Short on time? Skip this slide, nothing later needs it.
-->

---

# A couple of last notes

<div class="grid grid-cols-[1.25fr_1fr] gap-10 items-start">
<div class="text-xl">

<ol class="steps">
<li><b>Tomorrow, Wednesday</b><br />A summary lecture, the last one. Then only your project</li>
<li><b>Friday 22 January, midnight</b><br />Code and report on your main branch. We collect them automatically</li>
<li><b>Your coding agent’s traces</b><br />One upload per person, on DTU Learn</li>
</ol>

<div class="mt-4">

Please fill in the <a href="https://evaluering.dtu.dk/">course evaluation</a>. And yes, the material will stay up.

</div>

</div>
<div class="text-xl">

<div class="col">

### “How many boxes on the checklist?”

No, there is not a specific number I look for.

</div>
<div class="col hl mt-6">

### “Do we need the cloud?”

Yes, you need to have some cloud in the project.

</div>
</div>
</div>

<div class="footline">Dates and hand-ins: the project page on the course site.</div>

---

# Today: make something fast

<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>

<ol class="steps text-lg">
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/data_loading/">Distributed data loading</a></b><br />Thousands of photos on disk. How many workers does your laptop like?</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/profiling/">Profiling</a></b><br />Find the line that eats your time. There is one</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/inference/">Scalable inference</a></b><br />Quantize, prune, distill. Why did the file not shrink?</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/distributed_training/">Distributed training</a></b><br />If you can get two GPUs. Why is it not twice as fast?</li>
</ol>

<div class="callout mt-3 text-xl">

Guess, measure, **measure again**. Our first run said FP16 is twice as fast. The laptop was just overheated.

</div>

</div>
<LifecycleLoop :highlight="['Train', 'Deploy']" center="faster" :size="370" />
</div>

<div class="footline">The first one is for everybody. The other three are optional: pick the one your project needs.</div>

---

# Sources

<div class="sources">

[1] t0st, [How I cut GTA Online loading times by 70%](https://nee.lv/2021/02/28/How-I-cut-GTA-Online-loading-times-by-70/), 28 February 2021, with updates of 15 and 16 March

[2] Donald E. Knuth, [Structured Programming with go to Statements](https://doi.org/10.1145/356635.356640), ACM Computing Surveys, 1974

[3] Li et al., [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704), VLDB 2020

[4] Goyal et al., [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677), 2017

[5] Llama team, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), 2024

[6] Lightning, [Strategy](https://lightning.ai/docs/pytorch/stable/extensions/strategy.html), read December 2026

[7] Sanh et al., [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108), 2019

[8] Andrej Karpathy, [autoresearch](https://github.com/karpathy/autoresearch) and [nanochat](https://github.com/karpathy/nanochat), 2026

[9] PyTorch, [Automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html) and [PyTorch 2.x: faster, more pythonic](https://pytorch.org/get-started/pytorch-2-x/), the torch.compile benchmark

[10] Huang et al., [Accelerating Training on NVIDIA GPUs with PyTorch Automatic Mixed Precision](https://pytorch.org/blog/accelerating-training-on-nvidia-gpus-with-pytorch-automatic-mixed-precision/), 2020

Photos of hands: Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the [course mirror](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors), v1

</div>
