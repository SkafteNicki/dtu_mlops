---
theme: ../theme
title: Deployment
subtitle: Until now your model only talked to you. Today, strangers.
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: deployment
duration: 45min
layout: cover
defaults:
  layout: default
---

::figure::

<CoverScene />

---

<h1>Netflix paid $1,000,000 for a better model</h1>
<div class="grid grid-cols-[1.3fr_1fr] gap-8 items-center mb-4">
<div class="text-2xl">
<p>In 2006 they asked the world: predict our customers’ film ratings <strong>10% better</strong> than we do. Three years later, somebody did.</p>
<p><strong>What happened to the winning model?</strong></p>
</div>
<Cheque />
</div>
<Quiz :columns="3" :options="['It replaced the old one', 'It ran for one year', 'No customer ever used it']" :answer="2">
<p>“The additional accuracy gains that we measured did not seem to justify the <strong>engineering effort</strong> needed to bring them into a production environment.”</p>
</Quiz>
<div class="footline">[1] Amatriain & Basilico, <em>Netflix Recommendations: Beyond the 5 stars</em>, Netflix Tech Blog, 2012.</div>

---

<h1>The million-dollar model stayed in the drawer</h1>
<PrizeModels />
<div class="callout mt-3 text-xl">
<p>A model that nobody can call is <strong>a very expensive file</strong>. Yours is one too, until this afternoon.</p>
</div>
<div class="footline">[1] Netflix Tech Blog, 2012. One square per model; “hundreds” is drawn as 300. Their other reason: streaming had changed the problem.</div>

<!--
- The two that did go online needed work first: built for 100 million ratings, Netflix had 5 billion.
-->

---

<h1>Today one photo makes a trip</h1>
<Trip class="mt-3" />

<!--
- The map of the lecture: five questions, in this order.
-->

---

<h1>The happiest API in the world</h1>
<Socket class="mt-2" />
<div class="callout mt-3 text-xl">
<p>The toaster knows the front, not what is behind the wall. So you can <strong>swap the model and nobody has to buy a new toaster</strong>. Just never change the shape of the socket.</p>
</div>

<!--
- The Danish socket really does look like that.
- Not even Python is visible from the front: the client can be a phone, a website or a fridge.
-->

---

<h1>One photo, one request</h1>
<div class="pair mt-1">
  <div class="card">
    <div class="who"><mdi-cellphone /><div>the stranger sends</div></div>
    <div class="row"><span>method</span><div class="mono"><strong>POST</strong></div><small>here is something new</small></div>
    <div class="row"><span>URL</span><div class="mono">rps-….run.app<strong>/predict</strong></div><small>which of your functions</small></div>
    <div class="row"><span>body</span><img src="./images/rock.jpg" alt="A computer-generated hand making a rock" /><small>the photo, as bytes</small></div>
  </div>
  <div class="arrows" aria-hidden="true"><mdi-arrow-right-bold /><mdi-arrow-left-bold class="back" /></div>
  <div class="card hl">
    <div class="who"><mdi-robot-happy /><div>your API answers</div></div>
    <div class="row"><span>status</span><div class="mono"><strong>200</strong> OK</div><small>it worked</small></div>
    <div class="row tall">
      <span>body</span>
      <pre>{"class": "rock",
 "confidence": 0.81}</pre>
      <small>JSON: a Python dict that every language can read</small>
    </div>
  </div>
</div>
<div class="mt-4 text-xl">
<p>The server <strong>remembers nothing</strong> between two requests. That is why you can put ten copies of it next to each other.</p>
</div>

<style>
.pair { display: grid; grid-template-columns: 1fr auto 1fr; gap: 0.9rem; align-items: stretch; }
.pair .card { padding: 0.8rem 1.1rem; border: 2px solid var(--outline); border-radius: 8px; background: var(--surface); }
.pair .card.hl { border-color: var(--accent); }
.pair .who { display: flex; gap: 0.5rem; align-items: center; margin-bottom: 0.3rem; font-size: 1.35rem; font-weight: 700; }
.pair .row { display: grid; grid-template-columns: 4.2rem 1fr; gap: 0 0.6rem; align-items: center; padding: 0.5rem 0; border-top: 1px solid var(--line); }
.pair .row span { color: var(--muted); font-size: 1.1rem; }
.pair .row small { grid-column: 2; color: var(--muted); font-size: 1.05rem; }
.pair .row .mono, .pair pre { margin: 0; padding: 0 !important; background: none !important; font-family: var(--font-mono); font-size: 1.22rem !important; line-height: 1.5; }
.pair .row strong { color: var(--accent); }
.pair img { width: 6rem; height: 5.6rem; border-radius: 4px; object-fit: cover; }
.pair .arrows { display: flex; flex-direction: column; gap: 1.2rem; justify-content: center; font-size: 2.6rem; }
.pair .back { color: var(--accent); }
</style>

---

<h1>Nine lines later, your model is online</h1>
<div class="grid grid-cols-[1.18fr_1fr] gap-6 items-start">
<div>

```python
app = FastAPI()
model = load_model("model.pth")  # once, not per request

@app.post("/predict")
def predict(file: UploadFile):
    image = Image.open(file.file)
    probs = model(preprocess(image)).softmax(1)[0]
    k = int(probs.argmax())
    return {"class": CLASSES[k],
            "confidence": round(float(probs[k]), 2)}
```

```bash
uvicorn api:app --port 8000
```

</div>
<div>
<DocsShot />
<div class="mt-3 text-xl">
<p>FastAPI writes this page for you: <code>localhost:8000/docs</code></p>
</div>
</div>
</div>
<div class="callout mt-4 text-xl">
<p>Now a stranger can send <strong>anything</strong> to <code>/predict</code>. What would you send to break it?</p>
</div>
<div class="footline">FastAPI [2]. This is the whole app, without the imports and the two helpers from your own project.</div>

---
clicks: 2
---

<h1>A QA engineer walks into a bar</h1>
<Bar :shown="$clicks > 0" />
<div v-click="2" class="mt-3 text-2xl">
<p>Then the first <strong>real</strong> customer walks in and asks where the bathroom is. <strong>The bar bursts into flames.</strong></p>
</div>
<div class="footline">Joke: Bill Sempf, 2014 [3], ending by Brenan Keller, 2018 [4]. Answers: our run of the nine lines. Cloud Run gives you 512 MB unless you ask for more [5].</div>

<!--
- 500 means "my fault", 4xx "your fault". An empty file should be a 400.
-->

---
clicks: 2
---

<h1>Our first real customer. What will the model say?</h1>
<Stranger :step="$clicks">
<Discuss label="With your hand, on three">
<p><strong>Rock, paper or scissors?</strong> We sent a real iPhone photo with all three in it.</p>
</Discuss>
</Stranger>
<div class="footline">Our measurement on a real photo of a sculpture with all three [6]. The drawing stands in for it.</div>

<!--
- The note is the EXIF orientation. The file also holds the GPS position: think before you store what strangers send.
- One line fixes it: ImageOps.exif_transpose(image).
-->

---

<h1>Keep the bar open: write the jokes down as tests</h1>
<div class="grid grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] gap-6" style="--slidev-code-line-height: 1.26rem">

```python
client = TestClient(
    app, raise_server_exceptions=False)

def order(content):
    return client.post("/predict",
                       files={"file": content})

def test_beer():
    r = order(open("rock.png", "rb"))
    assert r.json()["class"] == "rock"

def test_zero_beers():
    r = order(b"")
    assert r.status_code == 400

def test_bathroom():
    assert client.get("/wc").status_code == 404
```

<div>

```text
$ pytest test_api.py
.F.

>  assert r.status_code == 400
E  assert 500 == 400

1 failed, 2 passed in 2.50s
```

<div class="mt-4 text-xl">
<p>This tests the <strong>whole API</strong>, on your own laptop. You don’t even start a server.</p>
</div>
<div class="callout mt-4 text-xl">
<p>Somebody finds a new way to break it? <strong>It becomes a test.</strong></p>
</div>
</div>
</div>
<div class="footline">Our run, output shortened. 400 means “your fault”, 500 means “my fault”. Today’s module API testing starts here.</div>

<!--
- An app that loads its model in a lifespan needs `with TestClient(app) as client`. The module shows it.
-->

---

<h1>Where is the answer made, and when?</h1>
<ThreePlaces class="mt-2" />
<div class="footline">A fourth kind: a stream, where events keep coming, for example from sensors. A chatbot that types word by word is still “online”.</div>

---
clicks: 4
---

<h1>Rock, paper, scissors: where do you run it?</h1>
<VoteHands :step="$clicks" />
<div class="footline">[7] Spotify, 2025. [8] Visa: every payment gets a risk score while it is processed. [9] Apple. Hands: Laurence Moroney, CC BY 2.0 [10].</div>

<!--
- Everybody votes with one hand, on three. One click per case.
- For the last one let two people who disagree argue.
-->

---

<h1>Where should I run my stuff?</h1>
<div class="text-xl mb-4">
<p>It depends: how much do you want to take care of? <strong><span style="color: var(--accent)">Red</span></strong> is your job.</p>
</div>
<div class="cols">
<div>
  <div class="name">Cloud Run functions</div>
  <div class="layer mine">your code</div>
  <div class="layer">container</div>
  <div class="layer">how many copies</div>
  <div class="layer">the machine</div>
  <div class="use">one Python function</div>
  <span class="tag solid">today</span>
</div>
<div>
  <div class="name">Cloud Run</div>
  <div class="layer mine">your code</div>
  <div class="layer mine">container</div>
  <div class="layer">how many copies</div>
  <div class="layer">the machine</div>
  <div class="use">any container</div>
  <span class="tag solid">today</span>
</div>
<div>
  <div class="name">Kubernetes Engine</div>
  <div class="layer mine">your code</div>
  <div class="layer mine">container</div>
  <div class="layer mine">how many copies</div>
  <div class="layer">the machine</div>
  <div class="use">many services, a team to run them</div>
</div>
<div>
  <div class="name">Compute Engine</div>
  <div class="layer mine">your code</div>
  <div class="layer mine">container</div>
  <div class="layer mine">how many copies</div>
  <div class="layer mine">the machine</div>
  <div class="use">a plain VM, like yesterday</div>
</div>
</div>
<div class="footline">After the sketchnote “Where should I run my stuff?” by Priyanka Vergadia [11]. Red as we see it; GKE Autopilot takes over more. Cloud Run functions used to be called Cloud Functions.</div>

<style>
.cols { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }
.cols .name { margin-bottom: 0.45rem; font-size: 1.3rem; font-weight: 700; white-space: nowrap; }
.cols .layer { display: grid; height: 2.45rem; margin-bottom: 0.35rem; border: 1.5px solid var(--outline); border-radius: 4px; background: var(--surface); color: var(--muted); font-size: 1.15rem; place-items: center; }
.cols .mine { border-color: var(--accent); background: var(--accent); color: var(--on-accent); font-weight: 600; }
.cols .use { margin: 0.3rem 0; font-size: 1.15rem; line-height: 1.25; }
</style>

<!--
- Second half: continuous deployment, near the end of the Cloud deployment exercises.
- "Allow public access" means anybody can call it and you pay. Google suggests a maximum of 3 instances as a start.
-->

---
clicks: 2
---

<h1>The app needs 2.3 seconds. What do you fix first?</h1>
<SlowApp :step="$clicks" />
<div v-if="$clicks > 0" class="grid grid-cols-2 gap-8 mt-3 text-xl">
<div>
<p>The model looks at <strong>64 × 64 pixels</strong>. We sent it 12 million.</p>
</div>
<div :class="{ invisible: $clicks < 2 }" class="callout">
<p><strong>Measure before you optimize.</strong> The model was 2 of our 2,300 milliseconds.</p>
</div>
</div>
<div class="footline"><p>Our laptop, one phone photo, median of 25.</p> <p v-if="$clicks > 0">Upload: 5.8 MB at 23 Mbit/s, the median on Danish mobile networks [12], without other network delays.</p></div>

<!--
- Let them vote, then click. Most vote for the model or the server.
- Second click: the phone shrinks the photo to 512 pixels before it sends it.
-->

---

<h1>The first visitor wakes up the model</h1>
<div class="strip mt-1">
  <div class="panel">
    <div class="time">03:11. All quiet</div>
    <div class="scene"><Robot mood="asleep" :size="172" /><div class="buzz"><mdi-cellphone-sound /></div></div>
  </div>
  <div class="panel">
    <div class="time">03:12. A stranger</div>
    <div class="scene"><Robot mood="worried" arms="shrug" :size="172" /><Say tail="none"><div class="mono">import torch</div><div>One moment…</div></Say></div>
  </div>
  <div class="panel">
    <div class="time">Two seconds later</div>
    <div class="scene"><Robot mood="happy" arms="up" :size="172" /><div><Say tail="none">Rock! Hello?</Say><div class="gone">The stranger left.</div></div></div>
  </div>
</div>
<div class="grid grid-cols-3 gap-6 mt-5 text-xl">
<div class="col">
<p><strong>Why it sleeps.</strong> After at most 15 quiet minutes Cloud Run goes to zero copies. You pay nothing.</p>
</div>
<div class="col">
<p><strong>Buy it coffee.</strong> Keep one copy awake with <code>min-instances</code>. You pay for that.</p>
</div>
<div class="col hl">
<p><strong>Or wake up faster.</strong> Load less. Do we need all of PyTorch to say “rock”?</p>
</div>
</div>
<div class="footline">Our API on our laptop, from start to first answer, median of 5; the next answer takes 16 ms. In the cloud, finding a machine comes on top. [5] Google Cloud.</div>

<style>
.strip { display: grid; grid-template-columns: 0.78fr 1.15fr 1.07fr; gap: 0.8rem; }
.strip .panel { padding: 0.6rem 0.8rem 0.4rem; border: 3px solid var(--ink); border-radius: 6px; background: var(--surface); }
.strip .time { font-size: 1.15rem; font-weight: 600; }
.strip .scene { display: flex; gap: 0.4rem; align-items: center; height: 12.6rem; }
.strip .scene .mono { white-space: nowrap; font-family: var(--font-mono); font-size: 0.84em; font-weight: 700; line-height: 1.55; }
.strip .buzz { align-self: flex-end; margin-bottom: 1rem; color: var(--accent); font-size: 3.8rem; line-height: 1; }
.strip .gone { color: var(--muted); font-size: 1.1rem; line-height: 1.3; }
</style>

---

<h1>Train in PyTorch. Leave it at home</h1>
<div class="grid grid-cols-[1fr_1.25fr] gap-9 items-center">
<div>

```python
torch.onnx.export(model, (x,),
                  "model.onnx",
                  dynamo=True)
```

<div class="mt-4 text-xl">
<p><strong>ONNX</strong> is a file format for models: the layers and the weights, without your Python code. PyTorch writes it, <strong>ONNX Runtime</strong> runs it.</p>
</div>
<div class="callout mt-4 text-xl">
<p>Does it still say “rock”? <strong>Check that</strong> every time you make a model faster.</p>
</div>
</div>
<OnnxBars />
</div>
<div class="footline">Our laptop, 4 cores. First three rows: our API, with the CPU version of PyTorch. Last row: a bigger model. More ways to a faster model come in Scalable applications.</div>

---

<h1>32 strangers: one bus, or 32 taxis?</h1>
<TaxiBus />
<BatchBars class="mt-2" />
<div class="callout mt-3 text-xl">
<p>A bus only helps if the seats were empty. <strong>GPUs have a lot of empty seats.</strong> BentoML drives the bus for you.</p>
</div>
<div class="footline">ResNet-18, our laptop (4 cores, GTX 1060), median. Waiting for a full bus comes on top. Adaptive batching: today’s optional module, ML deployment.</div>

---
clicks: 1
---

<h1>How many strangers can one copy take?</h1>
<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-center">
<LoadChart :step="$clicks" />
<div class="text-xl">
<div v-if="$clicks === 0">
<p><strong>The median.</strong> With 64 strangers, half of them get their answer within 0.2 seconds.</p>
<div class="callout mt-5">
<p>Looks good enough to open the shop. <strong>Now look at the unlucky ones.</strong></p>
</div>
</div>
<div v-else>
<p><strong>The slowest 1%</strong>, called p99. They wait 2 seconds, on the same server at the same moment.</p>
<p>At about 200 photos a second this copy is full. Everybody else stands in line.</p>
<div class="callout mt-5">
<p>Cloud Run starts more copies when it gets busy. <strong>Set a maximum</strong>, you pay for all of them.</p>
</div>
</div>
</div>
</div>
<div class="footline">Our API on our laptop: one process, small photos, users who never pause, at most 210 photos per second. Google suggests at most 3 copies to start [5].</div>

---
clicks: 4
---

<h1>v2 is better on the test set. Who gets it first?</h1>
<Release :step="$clicks">
<div class="flex gap-4 items-center justify-center mb-6"><Robot mood="worried" badge="v1" :size="190" /><Robot mood="smug" arms="hips" badge="v2" :size="190" /><Say>I won on the test set. My turn!</Say></div>
<div class="callout text-2xl">
<p>v1 was good too: <strong>89%</strong> on the test set, then <strong>33%</strong> on real hands. So v2 meets the strangers <strong>slowly</strong>.</p>
</div>
</Release>
<div v-click="4" class="mt-3">

```bash
gcloud run services update-traffic rps --to-revisions=rps-v2=5     # canary
gcloud run services update-traffic rps --to-revisions=rps-v1=100   # the way back
```

</div>
<div class="footline">Traffic split and rollback on Cloud Run [13]. Real teams use such stages and keep the old model ready [14]. You can build all three next week, in Deployment testing.</div>

<!--
- Cloud Run can split traffic, but not copy it. For a shadow you write a small proxy.
- Try the rollback before you need it. Point back to Monday’s Knight Capital story.
-->

---

<h1>ChatGPT passed the A/B test and still had to go back</h1>
<div class="wrap">
  <div class="cards">
    <div class="card"><mdi-check-bold class="ok" /><div><strong>Offline tests</strong>“generally looked good”</div></div>
    <div class="card"><mdi-check-bold class="ok" /><div><strong>A/B test</strong>users “liked it”</div></div>
    <div class="card hl"><mdi-help class="hm" /><div><strong>A few expert testers</strong>it “felt” slightly off</div></div>
  </div>
  <div class="right">
    <div class="bot"><Robot mood="love" :size="150" /><Say>What a brilliant question! You are so right!</Say></div>
    <div class="out">April 2025: they shipped. It told people what they wanted to hear. <strong>The rollback started three days later.</strong></div>
  </div>
</div>
<div class="callout mt-6 text-xl">
<p>An A/B test answers <strong>the question you gave it</strong>. “Do people like it?” is not “Is it good for them?”</p>
</div>
<div class="footline">[15] OpenAI, <em>Expanding on what we missed with sycophancy</em>, 2 May 2025. The robot’s line is ours.</div>

<style>
.wrap { display: grid; grid-template-columns: 1fr 1.05fr; gap: 2rem; align-items: center; height: 19.6rem; }
.wrap .cards { display: grid; gap: 1rem; }
.wrap .card { display: flex; gap: 1.1rem; align-items: center; padding: 0.9rem 1.2rem; border: 2px solid var(--outline); border-radius: 8px; background: var(--surface); font-size: 1.3rem; line-height: 1.35; }
.wrap .card.hl { border-color: var(--accent); }
.wrap .card strong { display: block; font-size: 1.5rem; }
.wrap .ok, .wrap .hm { flex: none; font-size: 2.6rem; }
.wrap .hm { color: var(--accent); }
.wrap .bot { display: flex; gap: 0.8rem; align-items: center; }
.wrap .bot :deep(.say) { font-size: 1.4rem; }
.wrap .out { margin-top: 1rem; font-size: 1.45rem; line-height: 1.35; }
</style>

<!--
- Their own words: "Unfortunately, this was the wrong call."
-->

---

<h1>“Medium risk.” The shipment came five days late</h1>
<Medium />
<div class="mt-6 text-2xl">
<p>The dashboard only showed <strong>“Medium”</strong>, so the manager waited. Nobody told them about the 82%.</p>
</div>
<div class="callout mt-6 text-2xl">
<p>What should <strong>your</strong> <code>/predict</code> send back: <code>"rock"</code>, all three numbers, or “please take another photo”?</p>
</div>
<div class="footline">The shipment is a made-up case.</div>

---

<h1>Today: open your shop</h1>
<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>
<ol class="steps text-lg">
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/apis/">Requests and APIs</a></strong></div><div>First be the stranger, then the shop</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/cloud_deployment/">Cloud deployment</a></strong></div><div>Cloud Run gives you a URL. Send it to your neighbour</div></li>
<li><div><strong><a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/testing_apis/">API testing</a></strong></div><div>Order a lizard, then send a swarm of locusts</div></li>
</ol>
<div class="mt-3 text-lg">
<p>Hungry for more: <a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/ml_deployment/">ONNX and BentoML</a>, or <a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/frontend/">a frontend</a> for people who don’t speak JSON.</p>
</div>
<div class="callout mt-3 text-xl">
<p>In week 3 an API like this one gets <strong>photos of your own hands</strong>, and you watch what happens.</p>
</div>
</div>
<LifecycleLoop :highlight="['Package', 'Deploy']" center="today" :size="370" />
</div>

---

<h1>Sources</h1>
<div class="sources">
<p>[1] Amatriain &amp; Basilico, <a href="https://netflixtechblog.com/netflix-recommendations-beyond-the-5-stars-part-1-55838468f429">Netflix Recommendations: Beyond the 5 stars (Part 1)</a>, Netflix Tech Blog, 2012</p>
<p>[2] <a href="https://fastapi.tiangolo.com/">FastAPI documentation</a></p>
<p>[3] Bill Sempf, <a href="https://www.sempf.net/post/On-Testing1">On Testing</a>, 2014. [4] Brenan Keller, <a href="https://twitter.com/brenankeller/status/1068615953989087232">post of 30 November 2018</a></p>
<p>[5] Google Cloud, Cloud Run: <a href="https://docs.cloud.google.com/run/docs/configuring/services/memory-limits">memory</a>, <a href="https://docs.cloud.google.com/run/docs/about-instance-autoscaling">autoscaling</a>, <a href="https://docs.cloud.google.com/run/docs/configuring/max-instances-limits">maximum instances</a>, read December 2026</p>
<p>[6] Photo by Trevorrrrvalent: <a href="https://commons.wikimedia.org/wiki/File:University_Of_New_Mexico_Rock_Paper_Scissors_Statue.jpg">Rock Paper Scissors Statue</a>, by Kevin Box. Lizard: Nicolas Weghaupt, <a href="https://commons.wikimedia.org/wiki/File:Lacerta_agilis_03.jpg">CC0</a></p>
<p>[7] Spotify, <a href="https://newsroom.spotify.com/2025-06-30/discover-weekly-turns-10-celebrating-100-billion-tracks-streamed-and-a-decade-of-personalized-discovery">Discover Weekly turns 10</a>, 2025. [8] Visa, <a href="https://www.visa.com/en-us/solutions/fraud-management/fraud-scoring">Fraud scoring</a>. [9] Apple, <a href="https://support.apple.com/en-us/102381">About Face ID</a></p>
<p>[10] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the <a href="https://huggingface.co/datasets/skaftenicki/rock-paper-scissors">course mirror</a>, v1</p>
<p>[11] Priyanka Vergadia, <a href="https://cloud.google.com/blog/topics/developers-practitioners/where-should-i-run-my-stuff-choosing-google-cloud-compute-option">Where should I run my stuff?</a>, Google Cloud</p>
<p>[12] Speedtest Global Index, May 2026, through <a href="https://www.worlddata.info/europe/denmark/telecommunication.php">worlddata.info</a></p>
<p>[13] Google Cloud, <a href="https://docs.cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration">Rollbacks, gradual rollouts, and traffic migration</a></p>
<p>[14] Shankar et al., <a href="https://arxiv.org/abs/2209.09125">Operationalizing Machine Learning: An Interview Study</a>, 2022</p>
<p>[15] OpenAI, <a href="https://openai.com/index/expanding-on-sycophancy/">Expanding on what we missed with sycophancy</a>, 2025</p>
</div>
