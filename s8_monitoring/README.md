# Monitoring

[Slides](../slides/day11_monitoring.pdf){ .md-button }

<div class="grid cards" markdown>

- ![](../figures/icons/prometheus.png){align=right : style="height:100px;width:100px"}

    Learn how to instrument an API with Prometheus metrics, watch it in Grafana on an always-on VM and send an alert
    to a channel

    [:octicons-arrow-right-24: M18: System Monitoring](monitoring.md)

- ![](../figures/icons/evidentlyai.png){align=right : style="height:100px;width:100px"}

    Learn how to store a production window and detect data drift with a scheduled drift job that reports to your
    dashboard

    [:octicons-arrow-right-24: M19: Data Drifting](data_drifting.md)

- ![](../figures/icons/labelstudio.png){align=right : style="height:100px;width:100px"}

    Learn how to label a production window, rerun the pipeline, retrain and redeploy the model behind a promotion gate

    [:octicons-arrow-right-24: M20: Closing the Loop](closing_the_loop.md)

- ![](../figures/icons/gcp.png){align=right : style="height:100px;width:100px"}

    Learn how to roll out a new model safely with shadow deployments, canary deployments and A/B tests

    [:octicons-arrow-right-24: O10: Deployment testing](deployment_testing.md)

- ![](../figures/icons/opentelemetry.png){align=right : style="height:100px;width:100px"}

    Learn how to build an observer for your own coding agent, and find out how many tokens you use, on what, and what
    your agent did with them

    [:octicons-arrow-right-24: A9: Agent observability](agent_observability.md)

</div>

We have now reached the end of our machine-learning pipeline. We have developed, trained and deployed a model. The
question is whether you can trust that it still works as expected after a day without you intervening. What about a
month? What about a year?

Most models get worse over time, and nothing crashes when they do. Say you deployed a model that classifies photos of
hands playing rock, paper or scissors. Then people start sending photos from a new phone, in a darker room, against
another background. The API still answers every request in a few milliseconds, but the answers are wrong more often.
The code works as before. The model has to learn from the new photos, and for that you first need to notice the change,
and then you need a way to get the new photos back into training.

This session does both. We watch a deployed model at four **monitoring layers**:

| Layer | The question it answers | Covered in |
| --- | --- | --- |
| System | Is the machine and the process healthy? | [System monitoring](monitoring.md) |
| Service | Are requests answered, how fast, and how often do they fail? | [System monitoring](monitoring.md) |
| Data | Does the input still look like the reference data, the data the live model was trained on? | [Data drifting](data_drifting.md) |
| Model | Are the predictions still good? | [Data drifting](data_drifting.md) without labels, [Closing the loop](closing_the_loop.md) with them |

The system and service layers are classic DevOps monitoring and apply to any application. The data and model layers are
specific to machine learning: a change in the data is invisible to the service layer.

Monitoring tells you that the model needs new training data. The loop is how that data gets back into a new model:

<figure markdown>
![Image](figures/readme_retrain_model.png){ width="700" }
<figcaption>
<a href="https://www.evidentlyai.com/blog/machine-learning-monitoring-data-and-concept-drift"> Image credit </a>
</figcaption>
</figure>

The deployed model stores a **production window**, the requests it answered in a time span. Part of the window becomes
a new batch in `raw/`, the raw data, and a human labels it. A data pipeline rebuilds the training data from all
labelled batches, a candidate model is trained on its output and compared with the live model on a fixed holdout set,
and a promotion gate decides whether the candidate replaces the live model. You run the loop by hand first. Then you
track `raw/` with [DVC](../s2_organisation_and_version_control/dvc.md), so that a changed `.dvc` file starts the same
steps in a GitHub Actions workflow, which waits for a human approval before it deploys. The optional
[Deployment testing](deployment_testing.md) module shows how to roll out the candidate more carefully than an outright
swap.

The three core modules take about 2.5, 1.5 and 3 hours. They run on Rock-Paper-Scissors from start to end, and each
module builds on the cloud resources of the one before it. Each ends with a list of steps to apply it to your project:
do those in project time, not during the module.

!!! tip "Learning objectives"

    The learning objectives of this session are:

    * Know the four monitoring layers and which signals belong to each
    * Be able to instrument an API with Prometheus metrics, run Prometheus and Grafana on an always-on VM that you sized
        yourself, and send an alert on a service metric to a channel
    * Understand why scraping a serverless service only works while it runs one instance, and what production systems
        do instead
    * Be able to store a production window and detect data drift against the reference data with a scheduled drift job
        that reports to your monitoring stack, with thresholds you can explain
    * Be able to close the loop: turn a production window into labelled data, rerun the data pipeline, retrain, and
        redeploy behind a tested promotion gate, first by hand and then with GitHub Actions, started by a changed `.dvc`
        file
    * Know why the holdout set must never enter the training data, and how to keep it out
    * Understand what a human approval step before promotion adds and costs
    * Be able to roll out a new model with shadow deployments, canary deployments and A/B tests
