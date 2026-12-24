---
theme: ../theme
title: Deployment
info: Lecture in 02476 Machine Learning Operations, DTU
exportFilename: deployment
duration: 35min
layout: cover
---

# Deployment

Until now your model only talked to you. Today, strangers.

::figure::

<CoverScene />

---

# Netflix paid $1,000,000 for a better model

<div class="grid grid-cols-[1.3fr_1fr] gap-8 items-center mb-4">
<div class="text-2xl">

In 2006 they asked the world: predict our customers’ film ratings **10% better** than we do. Three years later, somebody did.

**What happened to the winning model?**

</div>
<Cheque />
</div>

<Quiz :columns="3" :options="['It replaced the old one', 'It ran for one year', 'No customer ever used it']" :answer="2">

“The additional accuracy gains that we measured did not seem to justify the **engineering effort** needed to bring them into a production environment.”

</Quiz>

<div class="footline">[1] Amatriain & Basilico, <i>Netflix Recommendations: Beyond the 5 stars</i>, Netflix Tech Blog, 2012.</div>

---

# The million-dollar model stayed in the drawer

<PrizeModels />

<div class="callout mt-3 text-xl">

A model that nobody can call is **a very expensive file**. Yours is one too, until this afternoon.

</div>

<div class="footline">[1] Netflix Tech Blog, 2012. One square per model; “hundreds” is drawn as 300. Their other reason: streaming had changed the problem.</div>

<!--
- The two that did go online needed work first: built for 100 million ratings, Netflix had 5 billion.
-->

---

# Today one photo makes a trip

<Trip class="mt-3" />

<!--
- The map of the lecture: five questions, in this order.
-->

---

# The happiest API in the world

<Socket class="mt-2" />

<div class="callout mt-3 text-xl">

The toaster knows the front, not what is behind the wall. So you can **swap the model and nobody has to buy a new toaster**. Just never change the shape of the socket.

</div>

<!--
- The Danish socket really does look like that.
- Not even Python is visible from the front: the client can be a phone, a website or a fridge.
-->

---

# One photo, one request

<OneRequest class="mt-1" />

<div class="mt-4 text-xl">

The server **remembers nothing** between two requests. That is why you can put ten copies of it next to each other.

</div>

---

# Nine lines later, your model is online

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

FastAPI writes this page for you: `localhost:8000/docs`

</div>

</div>
</div>

<div class="callout mt-4 text-xl">

Now a stranger can send **anything** to `/predict`. What would you send to break it?

</div>

<div class="footline">FastAPI [2]. This is the whole app, without the imports and the two helpers from your own project.</div>

---
clicks: 2
---

# A QA engineer walks into a bar

<Bar :shown="$clicks > 0" />

<div v-click="2" class="mt-3 text-2xl">

Then the first **real** customer walks in and asks where the bathroom is. **The bar bursts into flames.**

</div>

<div class="footline">Joke: Bill Sempf, 2014 [3], ending by Brenan Keller, 2018 [4]. Answers: our run of the nine lines. Cloud Run gives you 512 MB unless you ask for more [5].</div>

<!--
- 500 means "my fault", 4xx "your fault". An empty file should be a 400.
-->

---
clicks: 2
---

# Our first real customer. What will the model say?

<Stranger :step="$clicks">

<Discuss label="With your hand, on three">

**Rock, paper or scissors?** We sent a real iPhone photo with all three in it.

</Discuss>

</Stranger>

<div class="footline">Our measurement on a real photo of a sculpture with all three [6]. The drawing stands in for it.</div>

<!--
- The note is the EXIF orientation. The file also holds the GPS position: think before you store what strangers send.
- One line fixes it: ImageOps.exif_transpose(image).
-->

---

# Keep the bar open: write the jokes down as tests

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

This tests the **whole API**, on your own laptop. You don’t even start a server.

</div>

<div class="callout mt-4 text-xl">

Somebody finds a new way to break it? **It becomes a test.**

</div>

</div>
</div>

<div class="footline">Our run, output shortened. 400 means “your fault”, 500 means “my fault”. Today’s module API testing starts here.</div>

<!--
- An app that loads its model in a lifespan needs `with TestClient(app) as client`. The module shows it.
-->

---

# Where is the answer made, and when?

<ThreePlaces class="mt-2" />

<div class="footline">A fourth kind: a stream, where events keep coming, for example from sensors. A chatbot that types word by word is still “online”.</div>

---
clicks: 4
---

# Rock, paper, scissors: where do you run it?

<VoteHands :step="$clicks" />

<div class="footline">[7] Spotify, 2025. [8] Visa: every payment gets a risk score while it is processed. [9] Apple. Hands: Laurence Moroney, CC BY 2.0 [10].</div>

<!--
- Everybody votes with one hand, on three. One click per case.
- For the last one let two people who disagree argue.
-->

---

# Where should I run my stuff?

<div class="text-xl mb-4">

It depends: how much do you want to take care of? <span class="text-accent font-bold">Red</span> is your job.

</div>

<WhoManages />

<PushFlow class="mt-3" />

<div class="footline">After the sketchnote “Where should I run my stuff?” by Priyanka Vergadia [11]. Red as we see it; GKE Autopilot takes over more. Cloud Run functions used to be called Cloud Functions.</div>

<!--
- Second half: continuous deployment, near the end of the Cloud deployment exercises.
- "Allow public access" means anybody can call it and you pay. Google suggests a maximum of 3 instances as a start.
-->

---
clicks: 2
---

# The app needs 2.3 seconds. What do you fix first?

<SlowApp :step="$clicks" />

<div v-if="$clicks > 0" class="grid grid-cols-2 gap-8 mt-3 text-xl">
<div>

The model looks at **64 × 64 pixels**. We sent it 12 million.

</div>
<div :class="{ invisible: $clicks < 2 }" class="callout">

**Measure before you optimize.** The model was 2 of our 2,300 milliseconds.

</div>
</div>

<div class="footline">Our laptop, one phone photo, median of 25. Upload: 5.8 MB at 23 Mbit/s, the median on Danish mobile networks [12], without other network delays.</div>

<!--
- Let them vote, then click. Most vote for the model or the server.
- Second click: the phone shrinks the photo to 512 pixels before it sends it.
-->

---

# The first visitor wakes up the model

<ColdStrip class="mt-1"><template #late>Two seconds later</template></ColdStrip>

<div class="grid grid-cols-3 gap-6 mt-5 text-xl">
<div class="col">

**Why it sleeps.** After at most 15 quiet minutes Cloud Run goes to zero copies. You pay nothing.

</div>
<div class="col">

**Buy it coffee.** Keep one copy awake with `min-instances`. You pay for that.

</div>
<div class="col hl">

**Or wake up faster.** Load less. Do we need all of PyTorch to say “rock”?

</div>
</div>

<div class="footline">Our API on our laptop, from start to first answer, median of 5; the next answer takes 16 ms. In the cloud, finding a machine comes on top. [5] Google Cloud.</div>

---

# Train in PyTorch. Leave it at home

<div class="grid grid-cols-[1fr_1.25fr] gap-9 items-center">
<div>

```python
torch.onnx.export(model, (x,),
                  "model.onnx",
                  dynamo=True)
```

<div class="mt-4 text-xl">

**ONNX** is a file format for models: the layers and the weights, without your Python code. PyTorch writes it, **ONNX Runtime** runs it.

</div>

<div class="callout mt-4 text-xl">

Does it still say “rock”? **Check that** every time you make a model faster.

</div>

</div>
<OnnxBars />
</div>

<div class="footline">Our laptop, 4 cores. First three rows: our API, with the CPU version of PyTorch. Last row: a bigger model. More ways to a faster model come in Scalable applications.</div>

---

# 32 strangers: one bus, or 32 taxis?

<TaxiBus />

<BatchBars class="mt-2" />

<div class="callout mt-3 text-xl">

A bus only helps if the seats were empty. **GPUs have a lot of empty seats.** BentoML drives the bus for you.

</div>

<div class="footline">ResNet-18, our laptop (4 cores, GTX 1060), median. Waiting for a full bus comes on top. Adaptive batching: today’s optional module, ML deployment.</div>

---
clicks: 1
---

# How many strangers can one copy take?

<div class="grid grid-cols-[1.75fr_1fr] gap-7 items-center">
<LoadChart :step="$clicks" />
<div class="text-xl">
<div v-if="$clicks === 0">

**The median.** With 64 strangers, half of them get their answer within 0.2 seconds.

<div class="callout mt-5">

Looks good enough to open the shop. **Now look at the unlucky ones.**

</div>

</div>
<div v-else>

**The slowest 1%**, called p99. They wait 2 seconds, on the same server at the same moment.

At about 200 photos a second this copy is full. Everybody else stands in line.

<div class="callout mt-5">

Cloud Run starts more copies when it gets busy. **Set a maximum**, you pay for all of them.

</div>

</div>
</div>
</div>

<div class="footline">Our API on our laptop: one process, small photos, users who never pause, at most 210 photos per second. Google suggests at most 3 copies to start [5].</div>

---
clicks: 4
---

# v2 is better on the test set. Who gets it first?

<Release :step="$clicks">

<div class="flex gap-4 items-center justify-center mb-6"><Robot mood="worried" badge="v1" :size="190" /><Robot mood="smug" arms="hips" badge="v2" :size="190" /><Say>I won on the test set. My turn!</Say></div>

<div class="callout text-2xl">

v1 was good too: **89%** on the test set, then **33%** on real hands. So v2 meets the strangers **slowly**.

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
- Try the rollback before you need it. If Monday’s lecture told the Knight Capital story, point back to it.
-->

---

# ChatGPT passed the A/B test and still had to go back

<ShipIt />

<div class="callout mt-6 text-xl">

An A/B test answers **the question you gave it**. “Do people like it?” is not “Is it good for them?”

</div>

<div class="footline">[15] OpenAI, <i>Expanding on what we missed with sycophancy</i>, 2 May 2025. The robot’s line is ours.</div>

<!--
- Their own words: "Unfortunately, this was the wrong call."
-->

---

# Every number is right. The message is not

<div class="grid grid-cols-[1.12fr_1fr] gap-9 items-center">
<IqScreen />
<div>
<div class="flex gap-3 items-center"><Robot mood="smug" arms="hips" :size="215" /><Say class="text-2xl!">Top 90%! I’m telling everyone.</Say></div>
<div class="mt-5 text-2xl">

Your API can be online, fast and tested, and still **say it wrong**.

</div>
</div>
</div>

<div class="footline">Our drawing. IQ scores have mean 100 and standard deviation 15, so 90.88% of people score higher.</div>

---

# “Medium risk.” The shipment came five days late

<Medium />

<div class="mt-6 text-2xl">

The dashboard only showed **“Medium”**, so the manager waited. Nobody told them about the 82%.

</div>

<div class="callout mt-6 text-2xl">

What should **your** `/predict` send back: `"rock"`, all three numbers, or “please take another photo”?

</div>

<div class="footline">The shipment is a made-up case.</div>

---

# Today: open your shop

<div class="grid grid-cols-[1.35fr_1fr] gap-9 items-center">
<div>

<ol class="steps text-lg">
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/apis/">Requests and APIs</a></b><br />First be the stranger, then the shop</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/cloud_deployment/">Cloud deployment</a></b><br />Cloud Run gives you a URL. Send it to your neighbour</li>
<li><b><a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/testing_apis/">API testing</a></b><br />Order a lizard, then send a swarm of locusts</li>
</ol>

<div class="mt-3 text-lg">

Hungry for more: <a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/ml_deployment/">ONNX and BentoML</a>, or <a href="https://skaftenicki.github.io/dtu_mlops/latest/s7_deployment/frontend/">a frontend</a> for people who don’t speak JSON.

</div>

<div class="callout mt-3 text-xl">

In week 3 an API like this one gets **photos of your own hands**, and you watch what happens.

</div>

</div>
<LifecycleLoop :highlight="['Package', 'Deploy']" center="today" :size="370" />
</div>

---

# Sources

<div class="sources">

[1] Amatriain & Basilico, [Netflix Recommendations: Beyond the 5 stars (Part 1)](https://netflixtechblog.com/netflix-recommendations-beyond-the-5-stars-part-1-55838468f429), Netflix Tech Blog, 2012

[2] [FastAPI documentation](https://fastapi.tiangolo.com/)

[3] Bill Sempf, [On Testing](https://www.sempf.net/post/On-Testing1), 2014. [4] Brenan Keller, [post of 30 November 2018](https://twitter.com/brenankeller/status/1068615953989087232)

[5] Google Cloud, Cloud Run: [memory](https://docs.cloud.google.com/run/docs/configuring/services/memory-limits), [autoscaling](https://docs.cloud.google.com/run/docs/about-instance-autoscaling), [maximum instances](https://docs.cloud.google.com/run/docs/configuring/max-instances-limits), read December 2026

[6] Photo by Trevorrrrvalent: [Rock Paper Scissors Statue](https://commons.wikimedia.org/wiki/File:University_Of_New_Mexico_Rock_Paper_Scissors_Statue.jpg), by Kevin Box. Lizard: Nicolas Weghaupt, [CC0](https://commons.wikimedia.org/wiki/File:Lacerta_agilis_03.jpg)

[7] Spotify, [Discover Weekly turns 10](https://newsroom.spotify.com/2025-06-30/discover-weekly-turns-10-celebrating-100-billion-tracks-streamed-and-a-decade-of-personalized-discovery), 2025. [8] Visa, [Fraud scoring](https://www.visa.com/en-us/solutions/fraud-management/fraud-scoring). [9] Apple, [About Face ID](https://support.apple.com/en-us/102381)

[10] Laurence Moroney, Rock Paper Scissors, CC BY 2.0, from the [course mirror](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors), v1

[11] Priyanka Vergadia, [Where should I run my stuff?](https://cloud.google.com/blog/topics/developers-practitioners/where-should-i-run-my-stuff-choosing-google-cloud-compute-option), Google Cloud

[12] Speedtest Global Index, May 2026, through [worlddata.info](https://www.worlddata.info/europe/denmark/telecommunication.php)

[13] Google Cloud, [Rollbacks, gradual rollouts, and traffic migration](https://docs.cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration)

[14] Shankar et al., [Operationalizing Machine Learning: An Interview Study](https://arxiv.org/abs/2209.09125), 2022

[15] OpenAI, [Expanding on what we missed with sycophancy](https://openai.com/index/expanding-on-sycophancy/), 2025

</div>
