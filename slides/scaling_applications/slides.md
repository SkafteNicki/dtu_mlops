---
theme: ../theme
title: Scalable applications
subtitle: What is slow, and what does it cost to make it fast?
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: scaling_applications
duration: 45min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---

<h1>GTA Online needed six minutes to start. Why?</h1>
<div class="grid grid-cols-[1.12fr_1fr] gap-8 items-center mb-6">
<Loading />
<div class="text-2xl">
<p>Players waited for <strong>seven years</strong>. It must be the network, they said, or it is simply a very advanced game.</p>
<p>In 2021 one of them, t0st, had enough and <strong>measured</strong> it.</p>
</div>
</div>
<Quiz :columns="3" :options="['Drawing the city', 'Finding other players', 'Reading a price list']" :answer="2">
<p>And not even a long one. It took <strong>four of the six minutes</strong>.</p>
</Quiz>
<div class="footline">[1] t0st, <em>How I cut GTA Online loading times by 70%</em>, 2021. The loading screen is our drawing.</div>

---

<h1>It was reading a price list</h1>
<PriceList class="mt-2" />
<div class="grid grid-cols-[1.25fr_1fr] gap-8 mt-5 text-xl items-center">
<div>
<p>A text file with <strong>63,000 things to buy</strong>. For every single one, the game first counted all the letters that were left in the file.</p>
</div>
<div class="callout">
<p>Rockstar shipped the fix 16 days later, and sent t0st <strong>$10,000</strong>.</p>
</div>
</div>
<div class="footline">[1] t0st, 2021, measured on their own computer. The second bug: every new item was compared with all items before it, about 2 billion checks.</div>

<!--
- The tool was a free profiler for Windows that had not been updated in ten years.
-->

---
class: quote
---

<blockquote>
<p>We should forget about small efficiencies, say about 97% of the time: premature optimization is the root of all evil. <strong>Yet we should not pass up our opportunities in that critical 3%.</strong></p>
</blockquote>
<div class="mt-4 pl-8 text-xl text-muted">Donald Knuth, 1974. Most people stop after the first sentence.</div>
<div class="callout mt-10 text-2xl">
<p>First a system that <strong>works</strong>. Then find the 3%.</p>
</div>
<div class="footline">[2] Knuth, <em>Structured Programming with go to Statements</em>, ACM Computing Surveys, 1974.</div>

---
clicks: 1
---

<h1>Your training script from Day 1. How busy is the GPU?</h1>
<GpuBusy :shown="$clicks > 0" class="mt-3" />
<Discuss v-if="$clicks === 0" label="With your fingers, on three" class="mt-6">
<p>0 fingers: it sleeps. 10 fingers: it never stops. <strong>How many?</strong></p>
</Discuss>
<div v-else class="grid grid-cols-[auto_1fr] gap-8 mt-6 items-center">
<div class="big">20%</div>
<div class="text-2xl">
<p><strong>Two fingers.</strong> It waits 27 ms for 32 photos, then works for 8. On a rented GPU you pay for all 35.</p>
</div>
</div>
<div class="footline">Our measurement: the Day 1 solution on our laptop (4 cores, GTX 1060). A real trace: the first 14 batches of an epoch.</div>

---

<h1>How do I know if I am bottlenecked?</h1>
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
<p>One epoch: 5.9 seconds. Getting the photos ready: <strong>5.2</strong>.</p>
</div>
</Utilization>
<div class="footline">Our runs. cProfile makes the epoch twice as slow, and does not see the work on the GPU, so the last two rows look too short. torch.profiler sees it.</div>

---
clicks: 1
---

<h1>Would a faster GPU help?</h1>
<FasterCar class="mt-4" />
<div v-if="$clicks === 0" class="mt-6">
<Discuss label="Turn to your neighbour" :min="1">
<p>One epoch takes 2.8 seconds. You buy a GPU that is <strong>infinitely fast</strong>. How long now?</p>
</Discuss>
</div>
<div v-else class="grid grid-cols-[auto_1fr] gap-8 mt-6 items-center">
<div class="big">2.2 s</div>
<div class="text-2xl">
<p>You still wait for the tractor. The slowest part decides, <strong>so speed up the tractor</strong>.</p>
</div>
</div>
<div v-if="$clicks > 0" class="footline">Our measurement: a fifth of the epoch is GPU work, and only that part disappears. The rule has a name, Amdahl’s law.</div>

---
clicks: 1
---

<h1>Hire help for the tractor</h1>
<div class="grid grid-cols-[1fr_1.05fr] gap-9 items-center">
<div>

```python
DataLoader(train_set, batch_size=32,
           num_workers=4)
```

<div class="mt-4 text-xl">
<p>A <strong>worker</strong> is an extra process. It gets the next photos ready while the GPU trains on the last ones.</p>
</div>
<Discuss v-if="$clicks === 0" label="Guess" class="mt-5">
<p>2.8 seconds without help. <strong>How long with 4 workers?</strong> And with 8?</p>
</Discuss>
<div v-else class="callout mt-5 text-xl">
<p>One argument, <strong>3× faster</strong>. Eight only get in each other’s way: this laptop has four cores.</p>
</div>
</div>
<WorkerBars :values="[2.8, 2.3, 1.4, 0.9, 1.7]" :hide="$clicks === 0" :best="3" />
</div>
<div class="footline">Our measurement: seconds per epoch, Day 1 script, 2,370 photos. The fastest of at least four epochs.</div>

---

<h1>Hire help for a job that is already done</h1>
<div class="grid grid-cols-[1.12fr_1fr] gap-10 items-center">
<div>
<WorkerBars :values="[0.6, 0.8, 0.9, 1.0, 0.9]" :best="0" />
<div class="mt-2 text-xl">
<p>Same script, but nobody flips or rotates the photos. They lie ready in memory.</p>
</div>
</div>
<div>
<Balance />
<div class="callout mt-4 text-xl">
<p>Distributed computation is not always beneficial, it’s a <strong>trade-off</strong>.</p>
</div>
</div>
</div>
<div class="footline">Our measurement: seconds per epoch. Every batch now has to travel from a worker to the main process.</div>

---
clicks: 1
---

<h1>Half the bits. How much faster?</h1>
<div class="grid grid-cols-[1.12fr_1fr] gap-9 items-center">
<div>
<div v-if="$clicks === 0" class="text-xl">
<p>Remember these from Day 1? We train a ResNet-18 with each of them, on one old GPU.</p>
<Discuss label="Hands up" class="mt-5">
<p><strong>One of them is far behind. Which one?</strong></p>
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
<p>FP16 rounds a gradient of 0.00000001 to <strong>zero</strong>. The scaler multiplies it first. bfloat16 doesn’t need that.</p>
</div>
</div>
</div>
<Formats :shown="$clicks > 0" />
</div>
<BitRows v-if="$clicks === 0" class="mt-6" />
<div v-else class="callout mt-4 text-xl">
<p>Our card is from 2016. FP16 saves a third of the memory but no time, and bfloat16 is only <strong>imitated in software</strong>. Newer cards have special parts for 16 bits: <strong>1.5 to 5.5× faster</strong>.</p>
</div>
<div class="footline">Our measurement: batches of 32, GTX 1060. Memory: 0.8 GB with FP32, 0.5 GB with FP16. [9] PyTorch docs. [10] Huang et al., 2020: on V100 cards.</div>

---

<h1>Remember to compile your model</h1>

```python
model = torch.compile(model)   # reads your Python, writes faster code
```

<CompileCards class="mt-6" />
<div class="callout mt-5 text-2xl">
<p>One line to try, one line to delete. On a data-center GPU it usually pays: 163 open-source models trained <strong>43% faster</strong> on average.</p>
</div>
<div class="footline">Our measurements: 4 cores. The first call compiles, so never time that one. [9] PyTorch 2.0, 2022: NVIDIA A100.</div>

---
clicks: 2
---

<h1>How many browser tabs does your row have open?</h1>
<TabRow :step="$clicks" class="mt-2" />
<div class="mt-4">
<Discuss label="Row against row · 1 min">
<p>Find <strong>the average</strong> of your row. At the end <strong>everybody in the row</strong> knows it. You only talk to the person next to you.</p>
</Discuss>
</div>

<!--
- Let them do it before you click. Ask the fastest and the slowest row how they did it.
- Usual answers: one person counts for all (a parameter server), or a sum goes down the row and the average comes back.
- Somebody was looking for a pen? The whole row waited. GPUs have that problem too.
-->

---

<h1>You just did an all-reduce</h1>
<Replicas />
<div class="grid grid-cols-2 gap-8 mt-3 text-xl">
<div>
<p>You are a GPU, your tabs are your <strong>gradient</strong>. All get the same average, so all copies stay the same.</p>
</div>
<div class="callout">
<p><strong>Distributed data parallel</strong>: more photos per step, and only the gradients travel.</p>
</div>
</div>
<div class="footline">Made-up gradients, one weight. [3] Li et al., 2020. Real GPUs often use a ring: all of them talk at the same time, each with a piece.</div>

---

<h1>256 GPUs. How many times faster than one?</h1>
<div class="relative">
<Quiz :columns="3" :options="['256×', '230×', '128×']" :answer="[2]">
<ManyGpus class="mt-1" />
<div class="mt-4 text-xl">
<p>Same model, ResNet-50, in both papers. The rest is <strong>talking, and waiting for the slowest one</strong>.</p>
</div>
</Quiz>
<GpuGrid v-if="$clicks === 0" class="absolute left-0 -bottom-5" />
</div>
<div v-if="$clicks > 0" class="footline">[3] Li et al., <em>PyTorch Distributed</em>, 2020: one step took twice as long on 256 GPUs. [4] Goyal et al., 2017: from 29 hours to 1 hour.</div>

---

<h1>16,000 GPUs. Something breaks every 3 hours</h1>
<Failures class="mt-3" />
<div class="grid grid-cols-[1fr_1.1fr] gap-8 mt-6 items-center">
<div class="text-2xl">
<p>Meta, training Llama 3: <strong>54 days, 419 stops</strong> that nobody had planned. One broken GPU can stop all the others.</p>
</div>
<div class="callout text-2xl">
<p>Save <strong>checkpoints</strong>. Also on your one GPU, also tonight.</p>
</div>
</div>
<div class="footline">[5] Llama team, <em>The Llama 3 Herd of Models</em>, 2024, section 3.3.4. One cross per stop, spread evenly here. 47 planned stops not shown.</div>

---

<h1>Please don’t write this yourself</h1>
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
<p>Instead use any high-level framework. This one is Lightning. In Hugging Face it is <code>Trainer</code> or Accelerate.</p>
</div>
</div>
<div class="text-xl">
<div class="col">
<h2>Data parallel</h2>
<p>Copy the model, split the photos. <strong>Start here.</strong></p>
</div>
<div class="col mt-5">
<h2>Sharded</h2>
<p>Split the photos <strong>and</strong> the weights. A lot more talking.</p>
</div>
<div class="col hl mt-5">
<h2>Split the model by hand</h2>
<p>Just don’t.</p>
</div>
</div>
</div>
<div class="footline">[6] Lightning documentation. In plain PyTorch: DistributedDataParallel or fully_shard, started with torchrun. Today’s exercises show the first one.</div>

---
clicks: 1
---

<h1>What about inference?</h1>
<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-center">
<TrainOnce :shown="$clicks > 0" />
<div class="text-2xl">
<div v-if="$clicks === 0">
<p>You train <strong>once</strong>. Then you answer photo after photo.</p>
<p>When has answering cost more time than training?</p>
</div>
<div v-else>
<p>A popular app gets there before lunch.</p>
<p>Then a millisecond per answer is worth more than an hour of training.</p>
</div>
</div>
</div>
<Quiz v-if="$clicks === 0" class="mt-7" :columns="3" :options="['200 photos', '16,500 photos', '2 million photos']" :answer="1" />
<div v-else class="callout mt-7 text-2xl">
<p>One trick you know from last week: fill <strong>the bus</strong>. One you can guess: don’t answer the same photo twice (<strong>caching</strong>). Two more are next.</p>
</div>
<div class="footline">Our measurements on one laptop: 10 epochs of the Day 1 script; one photo through the same model in PyTorch, on the CPU. New model version? Empty the cache.</div>

---
clicks: 1
---

<h1>How few bits before you can’t see the scissors?</h1>
<Bits :shown="$clicks > 0" />
<div v-if="$clicks === 0" class="mt-5">
<Discuss label="Show me with your fingers">
<p>Now round the <strong>weights of our model</strong> like this. At how many bits does <strong>the model</strong> get lost?</p>
</Discuss>
</div>
<div v-else class="grid grid-cols-2 gap-8 mt-4 text-xl">
<div>
<p><strong>Quantization.</strong> Fewer digits per weight, and the model hardly notices. Until 3 bits: then every hand is paper, <strong>and it is 100% sure</strong>.</p>
</div>
<div class="callout">
<p>So stop at <strong>8 bits</strong>. ResNet-18 gets <strong>4× smaller</strong> and answers <strong>2× faster</strong>. Price: check the accuracy again.</p>
</div>
</div>
<div class="footline"><p>Our model (89% on 372 test images), one scale per layer.</p> <p v-if="$clicks > 0">Two other seeds got lost at 4 and at 3 bits. Speed: ONNX Runtime again, 23 ms and 11 ms.</p></div>

---
clicks: 2
---

<h1>Set 80% of the model to zero</h1>
<ScaleStrip :lines="['My file is too big.', 'I set 80% of my weights to zero!', 'So I only store the ones I kept.']" :step="$clicks" />
<div v-if="$clicks < 2" class="mt-5 text-2xl">
<p v-if="$clicks === 0"><strong>Pruning</strong>: set the weights that matter least to zero. It still gets 85% right.</p>
<p v-else><strong>Pruning</strong>: set the weights that matter least to zero. It still gets 85% right. <strong>Why is the file not smaller?</strong></p>
</div>
<div v-else class="mt-5 text-xl callout">
<p>A zero takes as much room as any other number. And for every weight you keep, you now also store <strong>where it was</strong>: up to 32 bytes of address for 4 bytes of weight.</p>
</div>
<div class="footline">Our model, files saved with torch.save. Not faster either: the hardware multiplies the zeros too. At 95% zeros, the sparse file does get smaller: 171 kB.</div>

---

<h1>Our own price list</h1>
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
<p>Only seven items, so you can read it faster than GTA. <strong>Start at the top.</strong></p>
</div>
<div class="footline">Ours, except [7] and [10]. First row: 15.3 seconds per epoch if we open every file again, 2.8 from memory. [7] DistilBERT keeps 97% of BERT’s score.</div>

---

<h1>Too lazy to try them all? Hire a night shift</h1>
<NightShift class="mt-2" />
<div class="grid grid-cols-[1.15fr_1fr] gap-8 mt-3 text-xl items-center">
<div>
<p>Andrej Karpathy let a coding agent loose on a training script. After two rounds it needs <strong>1.65 hours</strong> instead of <strong>2.02</strong>.</p>
</div>
<div class="callout">
<p>It improves <strong>the number you gave it</strong>, nothing else. Keep the test set out of reach.</p>
</div>
</div>
<div class="footline">[8] autoresearch and nanochat, March 2026: hours to train a model as good as GPT-2, on 8 GPUs. The README tells you to turn all permissions off: use a sandbox.</div>

<!--
- Short on time? Skip this slide, nothing later needs it.
-->

---

<h1>A couple of last notes</h1>
<div class="grid grid-cols-[1.25fr_1fr] gap-10 items-start">
<div class="text-xl">
<ol class="steps">
<li><strong>Tomorrow, Wednesday</strong><br data-visual-line-break>A summary lecture, the last one. Then only your project</li>
<li><strong>Friday 22 January, midnight</strong><br data-visual-line-break>Code and report on your main branch. We collect them automatically</li>
<li><strong>Your coding agent’s traces</strong><br data-visual-line-break>One upload per person, on DTU Learn</li>
</ol>
<div class="mt-4">
<p>Please fill in the <a href="https://evaluering.dtu.dk/">course evaluation</a>. And yes, the material will stay up.</p>
</div>
</div>
<div class="text-xl">
<div class="col">
<h3>“How many boxes on the checklist?”</h3>
<p>No, there is not a specific number I look for.</p>
</div>
<div class="col hl mt-6">
<h3>“Do we need the cloud?”</h3>
<p>Yes, you need to have some cloud in the project.</p>
</div>
</div>
</div>
<div class="footline">Dates and hand-ins: the project page on the course site.</div>

---

<h1>Today: make something fast</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>
<ol class="steps text-lg">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/data_loading/">Distributed data loading</a></strong></div><div>Thousands of photos on disk. How many workers does your laptop like?</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/profiling/">Profiling</a></strong></div><div>Find the line that eats your time. There is one</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/inference/">Scalable inference</a></strong></div><div>Quantize, prune, distill. Why did the file not shrink?</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s9_scalable_applications/distributed_training/">Distributed training</a></strong></div><div>If you can get two GPUs. Why is it not twice as fast?</div></li>
</ol>
<div class="callout mt-3 text-xl">
<p>Guess, measure, <strong>measure again</strong>. Our first run said FP16 is twice as fast. The laptop was just overheated.</p>
</div>
</div>
<LifecycleLoop :highlight="['Train', 'Deploy']" center="faster" :size="370" />
</div>
<div class="footline">The first one is for everybody. The other three are optional: pick the one your project needs.</div>

---

<h1>Sources</h1>
<div class="sources">
<p>[1] t0st, <a href="https://nee.lv/2021/02/28/How-I-cut-GTA-Online-loading-times-by-70/">How I cut GTA Online loading times by 70%</a>, 28 February 2021, with updates of 15 and 16 March</p>
<p>[2] Donald E. Knuth, <a href="https://doi.org/10.1145/356635.356640">Structured Programming with go to Statements</a>, ACM Computing Surveys, 1974</p>
<p>[3] Li et al., <a href="https://arxiv.org/abs/2006.15704">PyTorch Distributed: Experiences on Accelerating Data Parallel Training</a>, VLDB 2020</p>
<p>[4] Goyal et al., <a href="https://arxiv.org/abs/1706.02677">Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour</a>, 2017</p>
<p>[5] Llama team, <a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models</a>, 2024</p>
<p>[6] Lightning, <a href="https://lightning.ai/docs/pytorch/stable/extensions/strategy.html">Strategy</a>, read December 2026</p>
<p>[7] Sanh et al., <a href="https://arxiv.org/abs/1910.01108">DistilBERT, a distilled version of BERT</a>, 2019</p>
<p>[8] Andrej Karpathy, <a href="https://github.com/karpathy/autoresearch">autoresearch</a> and <a href="https://github.com/karpathy/nanochat">nanochat</a>, 2026</p>
<p>[9] PyTorch, <a href="https://docs.pytorch.org/docs/stable/amp.html">Automatic mixed precision</a> and <a href="https://pytorch.org/get-started/pytorch-2-x/">PyTorch 2.x: faster, more pythonic</a>, the torch.compile benchmark</p>
<p>[10] Huang et al., <a href="https://pytorch.org/blog/accelerating-training-on-nvidia-gpus-with-pytorch-automatic-mixed-precision/">Accelerating Training on NVIDIA GPUs with PyTorch Automatic Mixed Precision</a>, 2020</p>
<p>Photos of hands: Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the <a href="https://huggingface.co/datasets/skaftenicki/rock-paper-scissors">course mirror</a>, v1</p>
</div>
