![Logo](../figures/mlops_cycle.png){ align=right width="130"}

# Designing machine learning systems

---

!!! quote
    *Machine learning engineering is 10% machine learning and 90% engineering.* <br> <br>
    Chip Huyen, author of *Designing Machine Learning Systems*

Building machine learning systems is not just about training models and deploying them. The *success* of an ML system
depends heavily on its **design process**: how well you understand the problem, define the objectives and plan the
system architecture before writing a single line of code.

As ML engineers and practitioners, it is tempting to dive straight into the data and algorithms. However, failing to
think through the design can lead to systems that are brittle, inefficient or simply incapable of meeting real-world
requirements. Said in another way, we want to minimize the amount of rework that we have to do and the overall
[technical debt](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)
that we accumulate.

In addition, you are often not the only stakeholder in an ML project. Data engineers, data scientists, product managers
and business stakeholders all need a shared picture of what is being built. A clear design that can be communicated to
both technical and non-technical people is therefore crucial.

In this module you will fill out a design canvas for a machine learning system, calculate whether a model is worth
building at all, and simulate a system that slowly breaks itself while its error metric improves. You only need basic
Python, so the module can be done at any point in the course. A natural time is right before the first
[project day](../pages/projects.md).

## Product design vs systems design

Before we start developing any machine learning models, we need to motivate and design the application. A useful way to
think about this (taken from the excellent
[Made With ML course](https://madewithml.com/courses/mlops/product-design/)) is to split design into two phases:

```txt
Product design (What & Why)  →  Systems design (How)
```

* **Product design** asks *what* we are building and *why*. Who are the users? What pain are we removing? What does
    success look like in measurable terms? Is machine learning even the right approach, or would a heuristic do?
* **Systems design** asks *how* we engineer that product end-to-end: data, metrics, modeling principles, inference,
    feedback and the surrounding project constraints. Made With ML covers this in their
    [systems design lesson](https://madewithml.com/courses/mlops/systems-design/).

This course spends most of its time on the *operations* side of MLOps: containers, CI/CD, cloud, deployment, monitoring
and so on. Those tools only pay off if you know *what system* you are trying to build. This module is about
getting that picture in place *before* you pick tools.

## Thinking in systems

A useful mental model for production ML is a *closed loop*:

```txt
data → model → inference → decision → the real world → new data / feedback
```

If you only optimize the middle (the model), you ignore the parts that usually decide whether the project survives:
who acts on the prediction, how long labels take to arrive, what happens when the world drifts, and who is hurt when
the model is wrong.

A few ideas that show up again and again in well-designed ML systems:

* **Tradeoffs are inevitable.** Latency vs accuracy, batch vs online inference, interpretability vs performance,
    freshness vs cost. Write them down instead of discovering them in production.
* **Delays matter.** Labels may arrive weeks after a prediction. Retraining takes time. Drift detection always lags
    reality. Your design should say how the system behaves while you wait.
* **Feedback can be dangerous.** Predictions change user behavior, which changes the data you train on next. This is
    one of the classic sources of
    [hidden technical debt in ML systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
* **Local optima are easy.** A model with great offline accuracy and no plan for serving, monitoring or who gets to
    make the final decision is still a bad production system.

## From prediction to decision

A prediction has no value in itself. Value is created when somebody *does* something different because of it, and that
is something you can calculate before you train anything. Assume that acting on a case has a cost, that a bad outcome
has a cost, and that acting only prevents some fraction of the bad outcomes. Acting on a case is then worth it when

```txt
P(bad outcome) × fraction prevented × cost of bad outcome  >  cost of acting
```

Rearranging gives the probability threshold you should act at:

```txt
threshold = cost of acting / (fraction prevented × cost of bad outcome)
```

Three design decisions follow from this small formula:

* **The threshold comes from the problem, not from the model.** The default of 0.5 that most classifiers use is only
    right by coincidence. The formula also assumes that a predicted probability of 0.2 means that the outcome happens in
    20% of such cases, i.e. that the model is *calibrated*. Otherwise you are comparing the wrong number to the threshold.
* **Capacity can matter more than the threshold.** If your team can only handle 30 cases per day, then the system should
    rank the cases and the relevant metric is how many of the top 30 are correct (*precision at 30*), not accuracy.
* **The baseline is the alternative, not zero.** The value of a model is what it adds on top of the simple rule you would
    otherwise use, minus what it costs to build and operate.

## The MLOps canvas

To make the design process concrete, we use an MLOps canvas developed for this course. It is inspired by the
[Business Model Canvas](https://en.wikipedia.org/wiki/Business_Model_Canvas), the
[Machine Learning Canvas](https://www.ownml.co/machine-learning-canvas) by Louis Dorard, and the
[Made With ML canvas](https://madewithml.com/courses/mlops/product-design/), but tilted towards the questions that show
up when you actually try to *operate* ML in production.

<figure markdown>
![MLOps canvas](../canvas/canvas_en.png){ width="1000" }
<figcaption>
The one-page MLOps canvas (v1.1). Six columns, read left to right, from the problem to the risks.
</figcaption>
</figure>

The canvas comes as two PDFs:

* [One-page canvas](../canvas/canvas_en.pdf): what you fill out, either printed or with a PDF annotation tool
* [Full guide with questions and references](../canvas/full_mlops_canvas_en.pdf): prompts for every box

<figure markdown>
![A page from the MLOps canvas guide](../canvas/full_mlops_canvas_en_p3.png){ width="600" }
<figcaption>
A page from the full guide. Every box comes with guiding questions, here for the Problem column.
</figcaption>
</figure>

The canvas has six columns that you should fill **left to right**:

| Column | Boxes | What you are forced to answer |
| --- | --- | --- |
| **Problem** | Background, Value Proposition, Objectives | Why does this exist, and how do we know we succeeded? |
| **Data** | Data Collection, Data Verification and Governance | Where does the data come from, and can we trust it? |
| **Model** | Modelling, Metrics and Evaluation, Model Governance | How do we build, judge and version the model? |
| **Operations** | Inference, Decision | How are predictions produced and acted on? |
| **Monitoring** | Feedback, Lifetime | How do we learn after launch, and when do we retrain or retire? |
| **Risk** | Fairness, Explainability, Security | What can go wrong ethically, socially or adversarially? |

The header fields (Product name, Designed by, Date, Iteration) are not decoration. Treat the canvas as a *living*
document: bump the iteration number every time your understanding of the system changes in a meaningful way.

!!! tip "How to fill the canvas without getting stuck"

    * Prefer short, concrete sentences over slogans. "Reduce 30-day readmissions by 20%" beats "improve patient care".
    * On the first pass, finish the Problem and Data columns properly and only *stub* the later boxes.
    * Do **not** write tool names on the first pass (`Docker`, `MLflow`, `FastAPI`, ...). Describe *what* needs to happen;
        you will map tools onto the boxes later in the course.
    * Leaving Monitoring or Risk blank is itself a design smell. An open question is fine; silence is not.

### Worked example: inventory demand forecasting

Below is a compressed example of how a filled canvas might look for a retail inventory problem. Your own answers will
be shorter or longer depending on the project. The point is the *kind* of questions each box answers.

??? example "Retail company: inventory management"

    **Problem**

    *Background*
    : XYZ Retail overstocks some products and runs out of others, which wastes warehouse space and loses sales.
        Store managers currently order from gut feeling plus a crude moving average.

    *Value proposition*
    : Better demand forecasts should reduce holding costs while keeping popular products available. Managers still make
        the final order decision; the model recommends quantities.

    *Objectives*
    : Primary: reduce inventory holding cost by 15% while keeping product availability at 98%. Secondary: improve
        forecast accuracy by 20% vs the current baseline on a held-out period.

    **Data**

    *Data collection*
    : Daily sales, inventory levels and deliveries from the ERP; promotion calendars; store metadata. Labels for
        "true demand" are tricky during stock-outs (you only observe sales), so we need a policy for days where a
        product sold out.

    *Data verification and governance*
    : Schema checks on daily extracts; access limited to the inventory analytics team; no customer-level PII in the
        training tables. Document known biases (new stores, the COVID-19 years, one-off viral products).

    **Model**

    *Modelling*
    : Start with a strong baseline (seasonal naive / gradient-boosted trees on lag features) before any deep sequence
        model. Features include lags, prices, promotions, holidays and store type.

    *Metrics and evaluation*
    : Offline: MAE / RMSE and bias per store-category. Online / business: stock-out rate, overstock rate, holding cost.
        Slice metrics by store size and product velocity so a good average does not hide bad segments.

    *Model governance*
    : Models versioned; staging vs production; weekly retrain candidate compared against the champion on a replay
        window before promotion.

    **Operations**

    *Inference*
    : Nightly batch forecasts for the next 14 days, written back into the ordering system before the morning planning
        meeting. Latency is not critical; freshness and reliability are.

    *Decision*
    : Recommendations appear as suggested order quantities. Managers can override; overrides are logged. Fully
        automatic ordering is out of scope for v1.

    **Monitoring**

    *Feedback*
    : Compare forecast vs realized sales; track override rate (high override often means the model is not trusted or
        not useful). Every week, give a small random holdout of stores ample stock, so we keep observing true demand
        (you will see why in the exercises).

    *Lifetime*
    : Expect seasonal retrain; trigger review if MAE worsens by 10% for two consecutive weeks or if a category's
        stock-out rate spikes. Plan for retiring models that no longer beat the baseline.

    **Risk**

    *Fairness*
    : Avoid systematically under-serving smaller or rural stores if training data is dominated by flagship locations.

    *Explainability*
    : Managers need simple reasons for a recommendation (promotion next week, last year spike, ...), not only a number.

    *Security*
    : Protect commercial sales data; control who can push a model to production; watch for poisoned or manually edited
        training extracts.

## Connecting the canvas to the rest of the course

The rest of the course fills the canvas with *concrete* tools and practice. For every column you should be able to say
which modules make its boxes real:

| Canvas column | Where you meet it in the course |
| --- | --- |
| **Data** | [M8 on data version control](../s2_organisation_and_version_control/dvc.md) |
| **Model** | [M11 on config files](../s3_reproducibility/config_files.md), [M14 on logging](../s4_debugging_and_logging/logging.md) and [M19 on continuous machine learning](../s5_continuous_integration/cml.md) |
| **Operations** | [M22 on APIs](../s7_deployment/apis.md), [M23 on cloud deployment](../s7_deployment/cloud_deployment.md) and [M26 on frontends](../s7_deployment/frontend.md) |
| **Monitoring** | [M27 on data drifting](../s8_monitoring/data_drifting.md) and [M28 on system monitoring](../s8_monitoring/monitoring.md) |

Two columns are missing. No tool solves **Problem** for you, and **Risk** has no module of its own in this course. These
are exactly the columns where you need to do the thinking yourself.

## ❔ Exercises

[Exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s10_extra/exercise_files){ .md-button }

All exercises can be done on your own. If you already have a project group, the canvas is a good thing to fill out
together.

1. Open the [one-page canvas](../canvas/canvas_en.pdf) and the
    [question guide](../canvas/full_mlops_canvas_en.pdf). Pick **one** of the scenarios below, or use your course project
    if you already have one.

    ??? example "Scenario A: hospital readmissions"

        A hospital wants to predict which patients are at high risk of being readmitted within 30 days of discharge,
        so care teams can schedule follow-ups. Clinicians must stay in the loop for care decisions. Patient data is
        sensitive (think GDPR and health regulation). Labels arrive when readmission does or does not happen within
        30 days.

    ??? example "Scenario B: EV charging network"

        An energy company wants to decide where to place new charging stations and how to staff maintenance. They have
        usage logs from existing stations, traffic estimates and demographic data. City permits and grid capacity
        constrain what is possible. Wrong placement wastes capital for years.

    ??? example "Scenario C: content moderation assist"

        A community platform wants a model that flags potentially rule-breaking posts for human moderators. False
        positives annoy users; false negatives cause harm. Attackers may try to evade the model. Moderators disagree
        with each other, so labels are noisy.

    1. Fill all three Problem boxes and both Data boxes. Time-box yourself to roughly 5 minutes per box and do not
        write any tool names.

    2. Fill at least one box from each of the Model, Operations, Monitoring and Risk columns.

    3. Write down the simplest solution to your problem that does not use machine learning. This is the baseline your
        model has to beat.

        ??? success "Solution"

            For the three scenarios it could be:

            * A: call every patient that has already been admitted once within the last six months
            * B: place new stations next to the existing stations with the longest queues
            * C: flag posts that contain words from a blocklist or that are reported by at least two users

2. Take a short break, then go back to your canvas and spend 10 minutes trying to break your own design:

    * Cross out any objective that is not measurable
    * Mark where it is unclear who can override the model
    * Name one way the system can fail for weeks without anyone noticing

3. Let's now put numbers on scenario A. The hospital discharges 100 patients per day and 15% of them are readmitted. A
    readmission costs 20,000 DKK. A follow-up call costs 500 DKK and prevents 20% of the readmissions among the patients
    that are called. The nurses have time for 30 calls per day. All numbers are made up, but the calculation is the one
    you would do in practice.

    1. Above which predicted risk is it worth calling a patient?

        ??? success "Solution"

            The threshold is `500 / (0.2 × 20,000) = 0.125`. Notice how far this is from 0.5. A model that never predicts
            a risk above 0.5 can still be very useful.

    2. You have a model where 35% of the 30 highest ranked patients would be readmitted without a call. The simple
        rule of calling patients with a recent admission reaches 30%, and calling 30 random patients reaches 15%. What
        is the net value per day of each of the three strategies?

        ??? success "Solution"

            The value per day is `30 × (precision × 0.2 × 20,000 - 500)`:

            | Strategy | Precision at 30 | Net value per day |
            | --- | --- | --- |
            | Random | 15% | 3,000 DKK |
            | Simple rule | 30% | 21,000 DKK |
            | Model | 35% | 27,000 DKK |

            Most of the value comes from the simple rule. The model adds 6,000 DKK per day on top of it.

    3. Developing and operating the model costs 4,000 DKK per day more than the simple rule. Is it worth it? What if
        a call only prevents 10% of the readmissions instead of 20%?

        ??? success "Solution"

            With 20% prevented, the model adds 6,000 DKK for a cost of 4,000 DKK, so it is worth it. With 10% prevented,
            the model gives `30 × (0.35 × 0.1 × 20,000 - 500) = 6,000` DKK and the simple rule gives 3,000 DKK. The model
            now only adds 3,000 DKK for a cost of 4,000 DKK, a loss of 1,000 DKK per day, even though
            its predictions are exactly as good as before.

            The value of the system depends just as much on how well the *action* works as on how well the model works.
            You should therefore test the follow-up calls before you spend months on improving the model.

    4. The model is deployed and you want to monitor its precision. Every morning you calculate it from the patients
        that were discharged during the last 7 days, using the readmissions registered so far. What goes wrong?

        ??? success "Solution"

            A readmission is known the day it happens, but you only know that a patient was *not* readmitted after 30
            days. Recent patients that will be readmitted later still count as negatives, so the precision looks lower
            than it is. You should only evaluate on patients that were discharged at least 30 days ago. The price is that
            it takes more than 30 days before a drop in performance is visible, so you need a faster signal in the
            meantime, e.g. [monitoring drift in the input data](../s8_monitoring/data_drifting.md).

            There is also a second problem: the calls prevent some of the readmissions the model correctly predicted.
            The better the calls work, the worse the model looks.

4. We are now going to see a harmful feedback loop in action. The script
    [`feedback_loop.py`](https://github.com/SkafteNicki/dtu_mlops/tree/main/s10_extra/exercise_files/feedback_loop.py)
    simulates a simplified version of the inventory example. Every week a model forecasts the daily demand, 200 stores
    stock exactly that amount, and the model is retrained on the resulting sales. The true average demand never changes
    and the first forecast is equal to it.

    ??? example "The simulation"

        ```python linenums="1" title="feedback_loop.py"
        --8<-- "s10_extra/exercise_files/feedback_loop.py"
        ```

    1. Read through the script, but do not run it yet. What do you expect happens to the forecast, the mean absolute
        error (MAE) and the lost sales over the 26 weeks?

    2. Run the script (it only needs `numpy`). Which of the columns could the company actually calculate from its own
        data, and what would they conclude from them?

        ??? success "Solution"

            You should see something like this:

            ```txt
            week  forecast   MAE  lost sales  leftover units
               0     100.0  10.2        9.6%            10.2
               5      74.5   1.9       27.0%             1.9
              10      66.7   1.0       34.5%             1.0
              15      62.4   0.8       38.2%             0.8
              20      59.3   0.5       40.7%             0.5
              25      56.9   0.4       43.9%             0.4
            ```

            The company can calculate everything except the lost sales, because nobody registers the customers that
            leave empty-handed. The error is nearly zero, so the model seems to become better every week. In reality the
            company loses over 40% of its sales.

            The MAE and the leftover units are identical, and that is a clue. A store never sells more than the forecast,
            so the only error that can be observed is stock that was not sold. Forecasting too little looks perfect.

            Sales can never be higher than the stock, so every retraining lowers the forecast, which lowers the stock,
            which lowers the sales. The model is not predicting demand anymore, it is predicting its own decisions.

    3. Fix the feedback loop by changing the script such that every week a new random 10% of the stores get 200 units per
        day no matter what the model says, and only retrain on the sales from these stores. What happens to the MAE and
        the lost sales? What does the fix cost?

        ??? success "Solution"

            ```python linenums="1" title="feedback_loop_solution.py"
            --8<-- "s10_extra/exercise_files/feedback_loop_solution.py"
            ```

            The forecast now stays around 100 and the lost sales around 10%. The MAE is *higher* than before, even though
            the system is much better. The price is more leftover units, because the 10% of stores are overstocked on
            purpose. You are paying for data that is not influenced by the model.

    4. The remaining 10% lost sales are not caused by the feedback loop. Where do they come from, and which part of the
        system would you change to reduce them?

        ??? success "Solution"

            Demand varies from day to day. Stocking exactly the average demand means that you run out roughly every second
            day. The forecast is fine, it is the *decision* that is wrong: stores should order the forecast plus a safety
            margin. How large the margin should be depends on the cost of a lost sale compared to the cost of a leftover
            unit, which is the same kind of calculation as in exercise 3.

5. Go back to your own canvas and make iteration 2:

    1. Draw the closed loop from data to feedback for your system. Mark one delay and one place where acting on the
        predictions changes your future data.

    2. Update the Objectives, Decision and Feedback boxes based on what you have learned in the last two exercises. At
        what threshold or capacity do you act, and how do you get data that is not influenced by the model?

    3. (Optional) If you are using the canvas for your course project, add it to your project repository next to the
        project description, and plan to revisit it after you have worked on deployment and monitoring.

## 🧠 Knowledge check

1. Your colleague shows you that the error of a deployed model has been decreasing every week since launch. Which question
    should you ask before celebrating?

    ??? success "Solution"

        Whether the data used for calculating the error is influenced by the model's own predictions. If it is, a
        decreasing error may only show that the model has become good at predicting its own decisions.

2. A model improves precision from 80% to 85%. Name two reasons why this may not create any value.

    ??? success "Solution"

        The action taken on the predictions may not work, there may not be capacity to act on more cases, a simple rule
        may already do equally well, or the improvement may be worth less than it costs to operate the model.

3. Why should you not write tool names on the first iteration of the canvas?

    ??? success "Solution"

        Tools answer *how*, and you first need to agree on *what* and *why*. If you start with the tools, you risk
        designing a system that fits the tools and not the problem.

## Additional resources

* [Made With ML on product design](https://madewithml.com/courses/mlops/product-design/) and
    [systems design](https://madewithml.com/courses/mlops/systems-design/)
* [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) by Google. Start with
    the first three rules, which are about what to do before you use machine learning at all.
* [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)
    by Sculley et al. The section on feedback loops describes the problem you simulated in the exercises.
* [MLOps Stack Canvas](https://ml-ops.org/content/mlops-stack-canvas), which is more oriented towards tools and
    infrastructure. It is useful when you later map the boxes to a concrete stack.
* [CRISP-ML(Q)](https://ml-ops.org/content/crisp-ml), a process model with quality assurance in every phase
* *Designing Machine Learning Systems: An Iterative Process for Production-Ready Applications* by Chip Huyen, which gives
    a fantastic overview of the processes that go into designing modern machine learning systems.
