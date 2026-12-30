# Data foundations

<div class="grid cards" markdown>

- ![](../figures/icons/data_layers.png){align=right : style="height:100px;width:100px"}

    Learn how to organize your data in bronze, silver and gold layers that can always be rebuilt, and how to trace a
    model back to the data it was trained on

    [:octicons-arrow-right-24: M9: Data layers & versioning](data_layers.md)

- ![](../figures/icons/labelstudio.png){align=right : style="height:100px;width:100px"}

    Learn how to label a batch of images in Label Studio, and how to store the labels such that you always know
    which labels a model was trained on

    [:octicons-arrow-right-24: M10: Labeling](labeling.md)

- ![](../figures/icons/pandera.png){align=right : style="height:100px;width:100px"}

    Learn how to stop bad data before it reaches your model, and how to correct it with a rule in git
    that says what was changed and why

    [:octicons-arrow-right-24: O4: Validation](validation.md)

- ![](../figures/icons/prefect.png){align=right : style="height:100px;width:100px"}

    Learn how to run your pipeline with an orchestrator that retries, logs and fails visibly, and how to pack it
    into a container that builds the same data everywhere

    [:octicons-arrow-right-24: M11: Pipelines](pipelines.md)

</div>

So far the data has been the part of our project that never changed. We downloaded a folder of images on the first day
and have used it ever since, while the code around it got version control, a fixed structure, a container and experiment
tracking. Outside of a course it is the other way around: the data changes all the time. New images arrive without
labels, people label them and make mistakes, and some files are broken. Every one of those changes ends up in the next
model.

Today we build the pipeline that handles this:

```mermaid
flowchart LR
    N[new images] -->|land| B[(bronze)]
    H[human] -->|label| B
    B -->|clean, split, validate| S[(silver)]
    S -->|resize| G[(gold)]
    G --> T[training]
```

We keep working on Rock-Paper-Scissors. You get a second batch of images that nobody has labeled yet, and by the end of
the day it is part of your training data. The same pipeline returns twice in the course: it moves to the cloud together
with your training, and in [Monitoring](../s8_monitoring/README.md) you rerun it with images from your deployed model.

!!! tip "Learning objectives"

    The learning objectives of this session are:

    * Know what the bronze, silver and gold layers hold, and why bronze is append-only
    * Be able to write a deterministic data pipeline and check that it is deterministic
    * Be able to split a dataset such that the split survives new data
    * Be able to label a batch of images and store the labels as a snapshot that never changes
    * Be able to check a dataset before it is used, and correct it without editing the original data
    * Be able to run a pipeline with an orchestrator, and in a container that gives the same result
    * Be able to record the lineage from bronze to trained model, and use it to find the data behind a model
