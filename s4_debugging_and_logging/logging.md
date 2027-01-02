![Logo](../figures/icons/w&b.png){ align=right width="130"}

# Logging

---

!!! info "Core Module"

[Logging](https://en.wikipedia.org/wiki/Logging_(computing)) in general refers to the practice of recording events
over time. Having proper logging in your applications can be extremely beneficial for a few reasons:

* *Debugging* becomes easier because we can output information about the state of our program, variables, values, etc.
    in a more structured way to help identify and fix bugs or unexpected behavior.

* When we move into a more production environment, proper logging is essential for *monitoring* the health and
    performance of our application.

* It can help in *auditing*, as logging info about specific activities, etc. can help keep a record of who did what
    and when.

* Having proper logging means that info is saved for later, which can be *analysed* to gain insight into the behavior of
    our application, such as trends.

We are in this course going to divide the kind of logging we can do into categories: application logging and experiment
logging. In general application logging is important regardless of the kind of application you are developing, whereas
experiment logging is important in machine learning-based projects where we do experiments.

## Application logging

The most basic form of logging in Python applications is the good old `print` statement:

```python
for batch_idx, batch in enumerate(dataloader):
    print(f"Processing batch {batch_idx} out of {len(dataloader)}")
    ...
```

This will keep a "record" of the events happening in our script, in this case how far we have progressed. We could even
change the print to include something like `batch.shape` to also have information about the current data being
processed. Using `print` statements is fine for small applications, but to have proper logging we need a bit more
functionality than what `print` can offer. Python actually comes with a great
[logging](https://docs.python.org/3/library/logging.html) module that defines functions for flexible logging. However,
it does require a bit more setup than just using `print`:

```python
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.info("This is an info message")
```

For this reason we are instead going to look at the [loguru](https://github.com/Delgan/loguru) package which makes Python
logging (stupidly) easy. Logging with loguru is essentially as easy as using `print`:

```python
from loguru import logger
logger.info("This is an info message")
```

The only core difference is that we need to understand what log levels are and how to use them. Levels essentially allow
us to get rid of statements like this:

```python
if debug:
    print(x.shape)
```

where the logging is conditional on the variable `debug` which we can set at runtime. Thus, it is something we can
disable for users of our application (`debug=False`) but have enabled when we develop the application (`debug=True`).
And it makes sense that not all things logged should be available to all stakeholders of a codebase. We as developers
probably always want the highest level of logging, whereas users of our code need less info, and we may want to
differentiate this based on users.

<figure markdown>
![Image](figures/logging_level.drawio.png){ width="800" }
</figure>

It is also important to understand the difference between logging and error handling. Error handling in
Python is done using `raise` statements and `try/except` like:

```python
def f(x: int):
    if not isinstance(x, int):
        raise ValueError("Expected an integer")
    return 2 * x

try:
    f(5)
except ValueError:
    print("I failed to do a thing, but continuing.")
```

Why would we ever need to log `warning`, `error`, `critical` levels of information, if we are just going to handle it?
The reason is that raising an exception is meant to change the *program flow at runtime* e.g. things we do not want the
user to do, but we can deal with in some way. Logging is always for *after* a program has run, to inspect what went
wrong. Sometimes you need one, sometimes the other, sometimes both.

### ❔ Exercises

If in doubt, always refer to the [documentation](https://loguru.readthedocs.io/en/stable/) for help.

1. Start by installing `loguru`:

    ```bash
    uv add loguru
    ```

2. Create a script called `my_logger.py` and try logging a few messages using `loguru`. Make sure to log at least one
    message of each level: `debug`, `info`, `warning`, `error` and `critical`.

    ??? success "Solution"

        ```python linenums="1" title="my_logger.py"
        --8<-- "s4_debugging_and_logging/exercise_files/my_logger.py"
        ```

3. Configure the logging level such that only messages of level `warning` and higher are shown. Confirm by rerunning
    the script.

    ??? success "Solution"

        ```python
        import sys
        from loguru import logger
        logger.remove()  # Remove the default logger
        logger.add(sys.stdout, level="WARNING")  # Add a new logger with WARNING level
        ```

        As an alternative you can set the `LOGURU_LEVEL` environment variable to `WARNING` before running the script.

4. Instead of sending logs to the terminal, let's instead log to a file. This can be beneficial, such that only
    `warning` level logs and higher are available to the user, but `debug` and `info` are still saved when the
    application is running. Change the code such that logs are saved to a file called `my_log.log`.

    ??? success "Solution"

        ```python
        import sys
        from loguru import logger
        logger.remove()  # Remove the default logger
        logger.add(sys.stdout, level="WARNING")  # Only warning and higher are shown to the user
        logger.add("my_log.log", level="DEBUG")  # All logs are saved to a file
        ```

    1. A common problem with logging to a file is that the file can grow very large over time. Luckily, loguru has
        a built-in feature for rotating logs. Add this feature to the logger, such that the log file is rotated when
        it reaches 100 MB.

        ??? success "Solution"

            ```python
            from loguru import logger
            logger.add("my_log.log", level="DEBUG", rotation="100 MB")
            ```

5. (Optional) Play around with some of the other features that loguru provides such as: `logger.catch` for catching
    errors and sending them to the logger, the `format` argument for changing the format (and color) of the logs and the
    `opt` method for lazy evaluation of logs.

6. (Optional) We already briefly touched on logging during the
    [module on config files using hydra](../s3_reproducibility/config_files.md). Officially, `loguru` and `hydra` do
    not really integrate because `hydra` uses the standard Python logging module. However, you can still use `loguru`
    with `hydra` by configuring `loguru` to save a log file to the same location as hydra is saving its logs. Try
    implementing this in your hydra project.

    ??? success "Solution"

        ```python linenums="1" title="my_logger_hydra.py"
        --8<-- "s4_debugging_and_logging/exercise_files/my_logger_hydra.py"
        ```

## Experiment logging

When most people think machine learning, we think about the training phase. Being able to track and log experiments
is an important part of understanding what is going on with your model while you are training. It can help you debug
your model and help tweak your models to perfection. Without proper logging of experiments, it can be really hard to
iterate on the model because you do not know what changes led to increase or decrease in performance.

The most basic logging we can do when running experiments is writing the metrics that our model is producing, e.g. the
loss or the accuracy to the terminal or a file for later inspection. We can then also use tools such as
[matplotlib](https://matplotlib.org/) for plotting the progression of our metrics over time. This kind of workflow may
be enough when doing smaller experiments or working alone on a project, but there is no way around using a proper
experiment tracker and visualizer when doing large-scale experiments in collaboration with others. It especially becomes
important when you want to compare performance between different runs.

There exist many tools for logging your experiments, with some of them being:

* [Tensorboard](https://www.tensorflow.org/tensorboard)
* [Comet](https://www.comet.ml/site/)
* [MLflow](https://mlflow.org/)
* [Weights & Biases](https://wandb.ai/site)

All of the frameworks offer many of the same functionalities, you can see a (biased) review
[comparing experiment tracking tools](https://dagshub.com/blog/best-8-experiment-tracking-tools-for-machine-learning-2023/).
We are going to use Weights & Biases (wandb), as it supports everything we need in this course. Additionally, it is an
excellent tool for collaboration and sharing of results. Note that Weights & Biases is now part of
[CoreWeave Forge](https://docs.coreweave.com/forge-whats-moved), so do not be confused when you end up on a CoreWeave
page: it is still the same tool, and the Python package is still called `wandb`.

<figure markdown>
![Image](figures/logging_wandb_example.png){ width="700" }
<figcaption>
Using the Weights & Biases (wandb) dashboard we can quickly get an overview and compare many runs over different
metrics. This allows for better iteration of models and training procedure.
</figcaption>
</figure>

### ❔ Exercises

1. Start by creating an account at [wandb](https://id.coreweave.com/signup). I recommend using your GitHub account but
    feel free to choose what you want. When you are logged in, you need to create an API key: click the account selector
    in the upper right corner, go to `User settings` and then the `API keys` section, and here create a new key. Copy
    the key for later use, but make sure that you do not share it with anyone or leak it in any way. Note that the full
    key is only shown once when you create it, so store it somewhere safe right away.

    !!! info "Create a team"

        Later in this module we are going to use the W&B Registry, which only accepts artifacts that have been logged
        to a *team* entity and not to your personal account. We therefore recommend that you apply for the free
        [academic plan](https://www.coreweave.com/forge-pricing) with your DTU email (which includes teams) and then
        create a team right away: on the W&B home page click `Create a team to collaborate` under *Teams* in the left
        sidebar, choose a name and click `Create team`. If you are working in a group, create one team for the whole
        group and invite the other members. Then use the team name as the `entity` whenever you log runs, either by
        setting `WANDB_ENTITY` (see the tip below) or by passing `entity="<team-name>"` to `wandb.init`.

    !!! tip ".env file"

        A good place to store not only your wandb API key but also other sensitive information is in a `.env` file.
        This file should be added to your `.gitignore` file to make sure that it is not uploaded to your repository.
        You can then load the variables in the `.env` file using the `python-dotenv` package. For more information
        see this [page](https://pypi.org/project/python-dotenv/).

        ```txt title=".env" linenums="1"
        WANDB_API_KEY=your-api-key
        WANDB_PROJECT=my_project
        WANDB_ENTITY=my_entity
        ...
        ```
        ```python title="load_from_env_file.py" linenums="1"
        from dotenv import load_dotenv
        load_dotenv()
        import os
        api_key = os.getenv("WANDB_API_KEY")
        ```

2. Next install wandb on your laptop.

    ```bash
    uv add wandb
    ```

3. Now connect to your wandb account.

    ```bash
    uv run wandb login
    ```

    You will be asked to provide the API key. The connection should remain open to the wandb server
    even when you close the terminal, such that you do not have to log in each time. If using `wandb` in a notebook
    you need to manually close the connection using `wandb.finish()`.

4. We are now ready to incorporate `wandb` into our code. We are going to continue development on our Rock-Paper-Scissors
    codebase from the previous sessions. For help, we recommend looking at this
    [quickstart](https://docs.coreweave.com/products/wandb/quickstart) and this
    [guide](https://docs.coreweave.com/products/wandb/integrations/pytorch) for PyTorch applications. Your first job is
    to alter your training script to include `wandb` logging which at least does the following:

    * Logs the hyperparameters of the model (the configuration).
    * Logs the training loss and training accuracy at each training step.

    ??? success "Solution"

        ```python linenums="1" title="train.py"
        --8<-- "s4_debugging_and_logging/exercise_files/weights_and_bias_solution.py"
        ```

    1. After running your model, check out the webpage. Hopefully you should be able to see at least one run with
        something logged.

    2. Now log something other than scalar values. This could be an image, a histogram or a matplotlib figure. In all
        cases the logging is still going to use `wandb.log` but you need extra calls to `wandb.Image`, etc. depending
        on what you choose to log.

        ??? success "Solution"

            In this solution we log the input images to the model every 25 steps. Additionally, we also log a histogram
            of the gradients to inspect if the model is converging. Finally, we create an ROC curve which is a matplotlib
            figure and log that as well.

            ```python linenums="1" title="train.py"
            --8<-- "s4_debugging_and_logging/exercise_files/weights_and_bias_solution2.py"
            ```

    3. Finally, we want to log the model itself. This is done by saving the model as an artifact and then logging the
        artifact. You can read much more about what artifacts are
        [in the wandb artifacts guide](https://docs.coreweave.com/products/wandb/artifacts), but they are essentially
        one or more files logged together with runs that can be versioned and equipped with metadata. Log the model
        after training and see if you can find it in the wandb dashboard.

        ??? success "Solution"

            In this solution we have added the calculating of final training metrics and when we then log the model
            we add these as metadata to the artifact.

            ```python linenums="1" title="train.py"
            --8<-- "s4_debugging_and_logging/exercise_files/weights_and_bias_solution3.py"
            ```

            After running the script you should be able to see the logged artifact in the wandb dashboard.

            <figure markdown>
            ![Image](figures/logging_wandb_artifact.png){ width="600" }
            </figure>

5. Going back to yesterday's topic of reproducibility, wandb also has great support for this. Assuming you now have done
    a few runs with wandb, where can you find information about a run that would let you reproduce it and what would
    the steps be to reproduce it (assuming code is stored in a git repository)?

    ??? success "Solution"

        <figure markdown>
        ![Image](figures/logging_wandb_run_overview.png){ width="600" }
        </figure>

        If you go to any run page in the wandb dashboard and click the `Overview` tab you can find the following
        information is available for reproducibility:

        * The git repository URL (if the code was in a git repository).
        * The exact git commit hash used for the run (if the code was in a git repository).
        * The exact command used to launch the run.
        * The exact system environment (OS, Python version, installed packages, etc.) used for the run.

        If you go to the `Files` tab you will also find that it has created a `requirements.txt` file with the
        installed packages. The steps to reproduce the run would then be:

        * Git clone the repository.
        * Checkout the specific commit hash.
        * Install dependencies, either by downloading the generated `requirements.txt` file or if the project comes
            with a `requirements.txt`/`uv.lock` file use that.
        * Run the exact same command as logged in the wandb dashboard.

6. Weights & Biases was created with collaboration in mind and let's therefore share our results with others.

    1. Let's create a report that you can share. Click the **New report** button (upper right corner when you are in
        a project workspace) and include some of the graphs/plots/images that you have generated in the report.

    2. Make the report shareable by first clicking the *Publish to project* button and then the *Share* button, where
        you can create a link that only gives access to view the report. Send a link to your report to a group member,
        fellow student or a friend. In the worst case that you have no one else to share with you can send a link to my
        email `nsde@dtu.dk`, so I can check out your awesome work 😃

7. When calling `wandb.init` you can provide many additional arguments. Some of the most important are

    * `project`
    * `entity`
    * `job_type`

    Make sure you understand what these arguments do and try them out. It will come in handy for your group work as they
    essentially allow multiple users to upload their own runs to the same project in `wandb`.

    ??? success "Solution"

        Relevant documentation can be found
        [here](https://docs.coreweave.com/products/wandb/ref/python/functions/init). The `project` indicates what
        project all experiments and artifacts are logged to. We want to keep this the same for all group members. The
        `entity` is the username of the person or team who owns the project, which should also be the same for all group
        members. The job type is important if you have different jobs that log to the same project. A common example is
        one script that trains a model and another that evaluates it. By setting the job type you can easily filter the
        runs in the wandb dashboard.

        <figure markdown>
        ![Image](figures/logging_wandb_job_type.png){ width="600" }
        </figure>

8. The `wandb` package also comes with a built-in feature for doing
    [hyperparameter sweeping](https://docs.coreweave.com/products/wandb/sweeps), which can be beneficial to get a better
    working model. Look through the documentation on how to do a hyperparameter sweep in wandb. You at least need to
    create a new file called `sweep.yaml` and make sure that you call `wandb.log` in your code on an appropriate value.

    1. Start by creating a `sweep.yaml` file. Relevant documentation can be found
        [in the wandb sweeps configuration guide](https://docs.coreweave.com/products/wandb/sweeps/define-sweep-configuration).
        We recommend placing the file in a `configs` folder in your project.

        ??? success "Solution"

            The `sweep.yaml` file will depend on the kind of hyperparameters your model accepts as arguments and how
            they are passed to the model. For this solution we assume that the model accepts the hyperparameters `lr`,
            `batch-size` and `epochs` and that they are passed as `--args` (with hyphens) (1) e.g. this would be how we
            run the script:
            {.annotate}

            1. :man_raising_hand: If the script you want to run hyperparameter sweeping is configured using
                [hydra](../s3_reproducibility/config_files.md) then you will need to change the default `command` config
                in your `sweep.yaml` file. This is because `wandb` uses `--args` to pass hyperparameters to the script,
                whereas `hydra` uses `args` (without the hyphen). See this
                [page](https://docs.coreweave.com/products/wandb/sweeps/define-sweep-configuration) for more
                information.

            ```bash
            python train.py --lr=0.01 --batch-size=32 --epochs=10
            ```

            The `sweep.yaml` could then look like this:

            ```yaml
            program: src/my_project/train.py  # change this
            name: sweepdemo
            method: bayes
            project: my_project  # change this
            entity: my_entity  # change this
            metric:
                goal: minimize
                name: validation_loss
            parameters:
                lr:
                    min: 0.0001
                    max: 0.1
                    distribution: log_uniform_values
                batch-size:
                    values: [16, 32, 64]
                epochs:
                    values: [5, 10, 15]
            run_cap: 10
            ```

            Note that the names under `parameters` have to match the arguments of your script. We write `batch-size`
            and not `batch_size` because `typer` replaces underscores with hyphens. The metric also has to be something
            that your script logs with `wandb.log`, in this case the loss on a validation set, meaning a part of the
            training data that the model is not trained on.

    2. Afterwards, you need to create a sweep using the `wandb sweep` command:

        ```bash
        uv run wandb sweep configs/sweep.yaml
        ```

        This will output a sweep id that you need to use in the next step.

    3. Finally, you need to run the sweep using the `wandb agent` command:

        ```bash
        uv run wandb agent <sweep_id>
        ```

        where `<sweep_id>` is the id of the sweep you just created. You can find the id in the output of the
        `wandb sweep` command. The reason that we first launch the sweep and then the agent is that we can have multiple
        agents running at the same time, parallelizing the search for the best hyperparameters. Try this out by opening
        a new terminal and running the `wandb agent` command again (with the same `<sweep_id>`).

    4. Inspect the sweep results in the wandb dashboard. You should see multiple new runs under the project you are
        logging the sweep to, corresponding to the different hyperparameters you tried. Make sure you understand the
        results and can answer what hyperparameters gave the best results and what hyperparameters had the largest
        impact on the results.

        ??? success "Solution"

            In the sweep dashboard you should see something like this:

            <figure markdown>
            ![Image](figures/logging_wandb_sweep.png){ width="600" }
            </figure>

            Importantly you can:

            1. Sort the runs based on what metric you are interested in, thereby quickly finding the best runs.
            2. Look at the parallel coordinates plot to see if there are any tendencies in the hyperparameters that
                give the best results.
            3. Look at the importance/correlation plot to see what hyperparameters have the largest impact on the
                results.

    If you want to know more about how such a search works, take a look at the module on
    [hyperparameter optimization](../s10_extra/hyperparameters.md).

9. Next we need to understand the [W&B Registry](https://docs.coreweave.com/products/registry) (formerly known as the
    model registry), which will be very important later on when we get to the deployment of our models. The registry is
    a centralized place for storing and versioning models. Importantly, any model in the registry is immutable, meaning
    that once a model is uploaded it cannot be changed. This is important for reproducibility and traceability of
    models.

    <figure markdown>
    ![Image](../figures/model_registry.png){ width="600" }
    <figcaption>
    A registry is in general a repository of a team's trained models where ML practitioners publish candidates
    for production and share them with others. Figure from [wandb](https://docs.coreweave.com/products/registry).
    </figcaption>
    </figure>

    1. The registry builds on the artifacts in wandb. Any model that is uploaded to the registry is
        stored as an artifact. This means that we first need to log our trained models as artifacts before we can
        register them in the registry. Make sure you have logged at least one model as an artifact before
        continuing. Note that artifacts logged to your personal account cannot be linked to a registry; artifacts
        need to be logged using a team entity (see the *Create a team* box in exercise 1).

    2. Next let's create a registry. Go to the [registry app](https://forge.coreweave.com/registry)
        (also found in the app menu in the upper left corner), open the `Overview` page and then click the
        `Create registry` button. Fill out the form:

        * Give the registry a name, e.g. `rock_paper_scissors_models`.
        * Choose the registry visibility, e.g. `Organization`.
        * Choose the accepted artifact types of the registry: select `Specify types` and add `model`.
        * (Optional) Provide a description of the registry.

        And click the create button.

        <figure markdown>
        ![Image](figures/logging_wandb_model_registry.png){ width="600" }
        </figure>

        You should now see that the registry has been created.

    3. We then need to link our artifact to a collection in the registry we just created. A registry can contain
        multiple collections, one for each task or use case. We can do the linking in two ways: either
        through the web interface or through the `wandb` API. In the web interface, go to the artifact you want to link
        to the registry and click the `Link to registry` button (upper right corner). Assume you instead want to
        do the linking using the Python SDK, how would you do that?

        ??? success "Solution"

            I would recommend two ways of linking:

            * Either this is done in the same script where the artifact is created and logged. In this case we can use
                the `run.link_artifact` method:

                ```python
                run.link_artifact(
                    artifact=artifact,
                    target_path="wandb-registry-<registry_name>/<collection_name>",
                    aliases=["latest"]
                )
                ```

                where `<registry_name>` is the name of the registry you just created and `<collection_name>` is the name
                of a collection within the registry. If the collection does not already exist, wandb automatically
                creates it.

            * Alternatively, if we want to link an already existing artifact to the registry we can use the
                `wandb.Api` to do so. We create a new file called `link_to_registry.py` for this purpose:

                ```python linenums="1" title="link_to_registry.py"
                import wandb
                api = wandb.Api()
                artifact_path = "<entity>/<project>/<artifact_name>:<version>"
                artifact = api.artifact(artifact_path)
                artifact.link(target_path="wandb-registry-<registry_name>/<collection_name>")
                ```

                In the code `<entity>`, `<project>`, `<artifact_name>`, `<version>`, `<registry_name>` and
                `<collection_name>` should be replaced with the appropriate values.

    4. We are now ready to consume our model, which can be done by downloading the artifact from the registry. In
        this case we use the wandb API to download the artifact.

        ```python
        import wandb
        api = wandb.Api()
        artifact_name = f"wandb-registry-<registry_name>/<collection_name>:<alias>"
        artifact = api.artifact(name = artifact_name)
        artifact_dir = artifact.download("<artifact_dir>")
        model = MyModel()
        model.load_state_dict(torch.load("<artifact_dir>/model.pth"))
        ```

        Try running this code with the appropriate values for `<registry_name>`, `<collection_name>`, `<alias>` and
        `<artifact_dir>`. Make sure that you can load the model and that it is the same as the one you trained.

    5. Each model in the registry has a version (`v0`, `v1`, ...) and one or more aliases. The most recently added
        model automatically receives the alias `latest`. Aliases are great for indicating where in the workflow a model
        is, e.g. if it is a candidate for production or if it is a model that is still being developed. Try adding an
        alias to one of your models in the registry.

    6. (Optional) A model always corresponds to an artifact, and artifacts can contain metadata that we can use to
        automate the process of registering models. We could for example imagine that we at the end of each week run
        a script that registers the best model from the week. Try creating a small script using the `wandb` API that
        goes over a collection of artifacts and registers the best one.

        ??? success "Solution"

            ```python linenums="1" title="auto_register_best_model.py"
            --8<-- "s4_debugging_and_logging/exercise_files/wandb_register_auto_script.py"
            ```

10. In the future it will be important for us to be able to run wandb inside a docker container (together with whatever
    training or inference we specify). The problem here is that we cannot authenticate wandb in the same way as the
    previous exercise; it needs to happen automatically. Let's therefore look into how we can do that.

    1. First we need to generate an authentication key, or more precisely an API key. This is in general the way any
        service (like a docker container) can authenticate. If you still have the key from exercise 1, you can use
        that one. If not, go to <https://forge.coreweave.com/wandb/home> and create a new key in the same way as in
        exercise 1: click the account selector in the upper right corner, go to `User settings` and then the `API keys`
        section. Note that the full key is only shown once, so copy it right away.

    2. Next create a new dockerfile called `wandb.docker` and add the following code

        ```dockerfile
        FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim
        WORKDIR /app
        RUN apt update && \
            apt install --no-install-recommends -y build-essential gcc && \
            apt clean && rm -rf /var/lib/apt/lists/*
        RUN uv init --bare && uv add wandb
        COPY wandb_tester.py wandb_tester.py
        ENTRYPOINT ["uv", "run", "wandb_tester.py"]
        ```

        and a new script called `wandb_tester.py` that contains the following code

        ```python
        --8<-- "s4_debugging_and_logging/exercise_files/wandb_tester.py"
        ```

        and then build the docker image. These two files are just a very minimal setup to test that we can authenticate
        a docker container with wandb.

    3. When we want to run the image, what we need to do is include an environment variable that contains the API key
        we generated. This will then authenticate the docker container with the wandb server:

        ```bash
        docker run -e WANDB_API_KEY=<your-api-key> wandb:latest
        ```

        Try running it and confirm that the results are uploaded to the wandb server (1).
        {.annotate}

        1. :man_raising_hand: If you have stored the API key in a `.env` file you can use the `--env-file` flag instead
            of `-e` to load the environment variables from the file e.g. `docker run --env-file .env wandb:latest`.

11. Feel free to experiment more with `wandb` as it is a great tool for logging, organizing and sharing experiments.

That is the module on logging. Please note that at this point in the course you will begin to see some overlap between
the different frameworks. While we mainly used `hydra` for configuring our Python scripts it can also be used to save
metrics and hyperparameters similar to how `wandb` can. Similar arguments hold for `dvc` which can also be used to
log metrics. In our opinion `wandb` just offers a better experience when interacting with the results after logging.
We want to stress that the combination of tools presented in this course may not be the best for all your future
projects, and we recommend finding a setup that works for you. That said, each framework provides specific features
that the others do not.

Finally, we want to note that while in this course we really try to showcase a lot of open-source frameworks, wandb
is not one. It is free to use for personal usage (with a few restrictions) but for enterprises it does require a
license. If you are eager to only work with open-source tools we highly recommend trying out
[MLflow](https://mlflow.org/), which offers the same overall functionalities as wandb.
