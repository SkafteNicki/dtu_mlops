![Logo](../figures/mlops_cycle.png){ align=right width="130"}

# Designing machine learning systems

---

!!! quote
    *Machine learning engineering is 10% machine learning and 90% engineering.* <br> <br>
    Chip Huyen, author of *Designing Machine Learning Systems*

Most of us have started a machine learning project by finding a dataset and training a model on it, and only later
started to think about who should use the model and for what. For a course project that is often fine. For a system that
other people depend on, it often means that large parts have to be redone when it turns out that the predictions come too
late, that the data is not available in production or that nobody needed the predictions in the first place. In this
module we look at how to *design* a machine learning system before building it, such that we avoid some of this rework
and the [technical debt](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)
that comes with it.

Another reason for spending time on the design is that you are rarely the only person involved in a project. Data
engineers, product managers and the people who are going to use the predictions all need to agree on what is being
built, and many of them do not read code. A design that fits on a single page gives you something to discuss with them.

We start with some general concepts and then introduce a canvas for writing down the design. In the exercises you will
fill out the canvas for a system of your own choice, calculate if a model is worth building, and simulate a system that
gets worse every week while its error metric improves. You only need basic Python, so the module can be done at any
point in the course, but a good time is right before the first [project day](../pages/projects.md).

## Product design vs systems design

The [Made With ML course](https://madewithml.com/courses/mlops/product-design/) splits the design into two phases, which
we are also going to use here:

```txt
Product design (what and why) -> Systems design (how)
```

* In *product design* we decide what we are building and why. This includes who the users are, which problem they have
    today and how we measure if we have solved it. It also includes asking if we need machine learning at all, because
    sometimes a simple rule is good enough.
* In *systems design* we decide how to build it. This covers data, metrics, modelling, inference and how we get feedback
    after deployment. Made With ML also has a
    [lesson on systems design](https://madewithml.com/courses/mlops/systems-design/) if you want more details.

Most of this course is about the tools you need for the second phase, such as containers, continuous integration, cloud
and monitoring. It is easier to choose between these tools when you already know what the system should do, which is why
we do not talk much about tools in this module.

## Thinking in systems

In most machine learning courses you get a dataset, train a model and report a metric. In production the model is only
one step in a loop:

```txt
data -> model -> inference -> decision -> the real world -> new data
```

Many of the problems you meet in production come from the other steps in the loop. In particular, it is worth thinking
about the following already in the design phase:

* You will have to make tradeoffs. A larger model may be more accurate but too slow for your users, and retraining every
    day keeps the model up to date but costs more than retraining every month. Write down what you choose and why, as
    you will most likely have forgotten the reason in half a year.
* There are delays in the loop. If you predict whether a customer cancels their subscription within the next three
    months, you have to wait three months to know if you were right. You need a plan for how to monitor the system in
    the meantime.
* The model can influence its own training data. If a bank only gives loans to the customers that the model approves, it
    never learns if the rejected customers would have paid back. This is called a *feedback loop*, and you will simulate
    one in the exercises.

## From prediction to decision

A prediction only creates value if somebody does something different because of it. How much value can often be
estimated before you have trained a single model. Assume that it costs something to act on a case, that a bad outcome
also has a cost, and that acting only prevents some fraction of the bad outcomes. It is then worth acting on a case when

```txt
P(bad outcome) × fraction prevented × cost of bad outcome > cost of acting
```

If we isolate the probability, we get the threshold we should use for our model:

```txt
threshold = cost of acting / (fraction prevented × cost of bad outcome)
```

Many classifiers use a threshold of 0.5 by default, but as you can see the correct threshold depends on the costs in
your problem and not on the model. Note that this only works if we can trust the probabilities, meaning that out of all
the cases where the model predicts 0.2, around 20% actually have the bad outcome. A model with this property is called
*calibrated*, and far from all models are.

Sometimes the threshold does not matter because you do not have the capacity to act on every case above it. If your team
can handle 30 cases per day, the model should instead rank the cases such that the team can take the top 30. The metric
to look at is then how many of those 30 are correct, which is called the *precision at 30*.

Finally, remember to compare with what you would have done without the model. If a simple rule already finds most of the
cases, the value of the model is only the extra cases it finds, minus the extra cost of building and running it.

## The MLOps canvas

For writing down the design we use an MLOps canvas that was developed for this course. It is inspired by the
[Business Model Canvas](https://en.wikipedia.org/wiki/Business_Model_Canvas), the
[Machine Learning Canvas](https://www.ownml.co/machine-learning-canvas) by Louis Dorard, and the
[Made With ML canvas](https://madewithml.com/courses/mlops/product-design/), but has
more focus on what happens after the model is deployed.

<figure markdown>
![MLOps canvas](exercise_files/canvas/canvas_en.png){ width="1000" }
<figcaption>
The one-page MLOps canvas (v1.1).
</figcaption>
</figure>

The canvas comes as two PDFs:

* [One-page canvas](exercise_files/canvas/canvas_en.pdf), which is the one you fill out. You can either print it or
    use a tool for annotating PDFs.
* [Full guide with questions and references](exercise_files/canvas/full_mlops_canvas_en.pdf), which helps you when you do
    not know what to write in a box.

<figure markdown>
![A page from the MLOps canvas guide](exercise_files/canvas/full_mlops_canvas_en_p3.png){ width="600" }
<figcaption>
A page from the full guide. The questions shown here are for the Problem column.
</figcaption>
</figure>

The canvas has six columns, which should be filled out from left to right:

| Column | Boxes | Questions to answer |
| --- | --- | --- |
| **Problem** | Background, Value Proposition, Objectives | Why are we doing this, and how do we know if we succeeded? |
| **Data** | Data Collection, Data Verification and Governance | Where does the data come from, and can we trust it? |
| **Model** | Modelling, Metrics and Evaluation, Model Governance | How do we build, judge and version the model? |
| **Operations** | Inference, Decision | How are predictions produced and acted on? |
| **Monitoring** | Feedback, Lifetime | How do we learn after launch, and when do we retrain or retire? |
| **Risk** | Fairness, Explainability, Security | Who can be harmed by the system, and who could try to attack it? |

At the top there are also fields for the date and the iteration. You are not expected to get everything right the first
time, so whenever you learn something that changes the design, update the canvas and increase the iteration number.

!!! tip "Tips for filling out the canvas"

    * Be specific. "Reduce 30-day readmissions by 20%" is something you can check later, "improve patient care" is not.
    * Spend most of the time on the Problem and Data columns in the first iteration. A few keywords are enough for the
        rest.
    * Do not write the names of tools such as `Docker` or `FastAPI` in the first iteration. Describe what needs to
        happen and choose the tools later.
    * If you do not know what to write in a box, then write down what you need to find out instead of leaving it empty.

### Worked example: inventory demand forecasting

Below is an example of a filled-out canvas for a company that wants to forecast how much of each product to order. It is
written in short form, similar to what fits on the canvas.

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
        meeting. It is fine if the forecasts take an hour to calculate, but they have to be ready every morning.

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

Many of the other modules in the course give you tools for a specific part of the canvas:

| Canvas column | Relevant modules |
| --- | --- |
| **Data** | [M8 on data version control](../s2_organisation_and_version_control/dvc.md) |
| **Model** | [M11 on config files](../s3_reproducibility/config_files.md), [M14 on logging](../s4_debugging_and_logging/logging.md) and [M19 on continuous machine learning](../s5_continuous_integration/cml.md) |
| **Operations** | [M22 on APIs](../s7_deployment/apis.md), [M23 on cloud deployment](../s7_deployment/cloud_deployment.md) and [M26 on frontends](../s7_deployment/frontend.md) |
| **Monitoring** | [M27 on data drifting](../s8_monitoring/data_drifting.md) and [M28 on system monitoring](../s8_monitoring/monitoring.md) |

The Problem column is not in the table because there is no tool that can define the problem for you. We do not have a
module on the Risk column either, so here we recommend looking at the references on the last page of the full guide.

## ❔ Exercises

[Exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s10_extra/exercise_files){ .md-button }

All exercises can be done individually. If you already have a project group, you can also fill out the canvas together.

1. Open the [one-page canvas](exercise_files/canvas/canvas_en.pdf) and the
    [question guide](exercise_files/canvas/full_mlops_canvas_en.pdf).
    Pick **one** of the scenarios below, or use your course project if you already have one.

    ??? example "Scenario A: hospital readmissions"

        A hospital wants to predict which patients are at high risk of being readmitted within 30 days of discharge, so
        care teams can schedule follow-ups. The final decision about care is always made by a clinician. Patient data is
        sensitive (GDPR and health regulation apply). Labels arrive when readmission does or does not happen within 30
        days.

    ??? example "Scenario B: EV charging network"

        An energy company wants to decide where to place new charging stations and how to staff maintenance. They have
        usage logs from existing stations, traffic estimates and demographic data. City permits and grid capacity
        constrain what is possible. A station in the wrong place is expensive to move.

    ??? example "Scenario C: content moderation assist"

        A community platform wants a model that flags potentially rule-breaking posts for human moderators. Users
        get annoyed if their harmless posts are flagged, but harmful posts that are missed can be much worse. Some users
        will try to trick the model. The moderators do not always agree with each other, so the labels are noisy.

    1. Fill all three Problem boxes and both Data boxes. Spend around 5 minutes per box and do not write the
        names of any tools.

    2. Fill at least one box from each of the Model, Operations, Monitoring and Risk columns.

    3. Write down the simplest solution to your problem that does not use machine learning. This is the baseline your
        model has to beat.

        ??? success "Solution"

            For the three scenarios it could be:

            * A: call every patient that has already been admitted once within the last six months
            * B: place new stations next to the existing stations with the longest queues
            * C: flag posts that contain words from a blocklist or that are reported by at least two users

2. Take a short break, then go back to your canvas and spend 10 minutes looking for problems in your own design:

    * Cross out any objective that is not measurable
    * Mark where it is unclear who can override the model
    * Name one way the system can fail for weeks without anyone noticing

3. In this exercise we are going to calculate the value of a model for scenario A. The hospital discharges 100 patients
    per day and 15% of them are readmitted. A readmission costs 20,000 DKK. A follow-up call costs 500 DKK and prevents
    20% of the readmissions among the patients that are called. The nurses have time for 30 calls per day. The numbers
    are made up, but you can do the same calculation for a real problem.

    1. Above which predicted risk is it worth calling a patient?

        ??? success "Solution"

            The threshold is `500 / (0.2 × 20,000) = 0.125`. This is much lower than 0.5, so a model that never
            predicts a risk above 0.5 can still be useful here.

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

            Notice that the simple rule already gives most of the value. The model only adds 6,000 DKK per day on top.

    3. Developing and operating the model costs 4,000 DKK per day more than the simple rule. Is it worth it? What if
        a call only prevents 10% of the readmissions instead of 20%?

        ??? success "Solution"

            If a call prevents 20% of the readmissions, the model adds 6,000 DKK per day and costs 4,000 DKK, so it is
            worth it. If a call only prevents 10%, the value of the model is `30 × (0.35 × 0.1 × 20,000 - 500) = 6,000`
            DKK and the value of the simple rule is 3,000 DKK. The model now adds 3,000 DKK but still costs 4,000 DKK,
            so we lose 1,000 DKK per day compared to using the simple rule.

            Nothing changed about the model or its precision between the two cases, only how well the calls work. It is
            therefore a good idea to test the effect of the calls before spending months on improving the model.

    4. The model is deployed and you want to monitor its precision. Every morning you calculate it from the patients
        that were discharged during the last 7 days, using the readmissions registered so far. What goes wrong?

        ??? success "Solution"

            A readmission is known the day it happens, but you only know that a patient was *not* readmitted after 30
            days. Recent patients that will be readmitted later still count as negatives, so the precision looks lower
            than it is. You should only evaluate on patients that were discharged at least 30 days ago. This also means
            that it takes more than 30 days before you can see a drop in performance, so in the meantime you need to
            look at something else, for example [drift in the input data](../s8_monitoring/data_drifting.md).

            Another problem is that the calls prevent some of the readmissions that the model correctly predicted. These
            patients are counted as mistakes, so the model looks worse the better the calls work.

4. In this exercise we are going to look at what a feedback loop can do to a system. The script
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
            leave empty-handed. The error is nearly zero, so the model seems to become better every week. In reality,
            over 40% of the demand is lost.

            You may also have noticed that the MAE and the leftover units are identical. A store never sells more than
            the forecast, so the only error we can observe is products that were not sold. If the forecast is too low,
            everything is sold and the error is zero.

            Because sales can never be higher than the stock, the forecast becomes a bit lower every time we retrain.
            The stores then order less, sell less, and the next forecast becomes even lower.

    3. Fix the feedback loop by changing the script such that every week a new random 10% of the stores get 200 units
        per day no matter what the model says, and only retrain on the sales from these stores. What happens to the MAE
        and the lost sales? What does the fix cost?

        ??? success "Solution"

            ```python linenums="1" title="feedback_loop_solution.py"
            --8<-- "s10_extra/exercise_files/feedback_loop_solution.py"
            ```

            The forecast now stays around 100 and the lost sales around 10%. The MAE is higher than before even though
            the system works much better, so the MAE alone could not have told us which of the two systems to prefer.
            The cost of the fix is more leftover units, because we on purpose overstock 10% of the stores to observe the
            real demand.

    4. The remaining 10% lost sales are not caused by the feedback loop. Where do they come from, and which part of the
        system would you change to reduce them?

        ??? success "Solution"

            Demand varies from day to day, so if a store orders exactly the average demand it will run out of stock
            roughly every second day. The forecast of the average is already correct, so we should instead change the
            decision such that stores order the forecast plus a safety margin. How large the margin should be depends on
            the cost of a lost sale compared to the cost of a leftover unit, which is the same kind of calculation as in
            exercise 3.

5. Finally, go back to your own canvas and make a second iteration:

    1. Draw the closed loop from data to feedback for your system. Mark one delay and one place where acting on the
        predictions changes your future data.

    2. Update the Objectives, Decision and Feedback boxes based on what you have learned in the last two exercises. At
        what threshold or capacity do you act, and how do you get data that is not influenced by the model?

    3. (Optional) If you are using the canvas for your course project, add it to your project repository next to the
        project description, and plan to revisit it after you have worked on deployment and monitoring.

## 🧠 Knowledge check

1. Your colleague shows you that the error of a deployed model has been decreasing every week since launch. What
    should you check before concluding that the model is improving?

    ??? success "Solution"

        You should check if the data used for calculating the error is influenced by the predictions of the model. In
        the simulation the error also decreased every week, but only because the stores ordered what the model told them
        to.

2. A model improves precision from 80% to 85%. Name two reasons why this may not create any value.

    ??? success "Solution"

        The action taken on the predictions may not work, there may not be capacity to act on more cases, a simple rule
        may already do equally well, or the improvement may be worth less than it costs to operate the model.

3. Why should you not write tool names on the first iteration of the canvas?

    ??? success "Solution"

        At that point you do not know what the system needs yet. If you start by choosing tools, it is easy to end up
        designing the system around them instead of around the problem.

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
* *Designing Machine Learning Systems: An Iterative Process for Production-Ready Applications* by Chip Huyen, which
    gives a fantastic overview of the processes that go into designing modern machine learning systems.
