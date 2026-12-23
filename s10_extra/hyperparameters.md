![Logo](../figures/icons/optuna.png){ align=right width="130"}

# Hyperparameter optimization

---

!!! info "Optional Module"

Hyperparameter optimization is not a new idea, but it has become more important with the rise of deep learning. There
are two main reasons for this:

* State-of-the-art results often come down to very small differences in performance, and good hyperparameters can help
    squeeze out a bit more
* Deep learning models can be sensitive to the choice of hyperparameters, so a bad choice may lead to a model that does
    not work at all

The problem is that training a single deep learning model can take days or even weeks, so we can rarely afford to try
every combination. We need a smarter way to search.

In this module we are going to use [Optuna](https://optuna.readthedocs.io/en/stable/index.html), a framework for
exactly that. It looks at the results so far to decide which values to try next, which is known as Bayesian
optimization, and it can stop a bad training run early. [Weights & Biases](../s3_reproducibility/logging.md) has a
similar feature called sweeps, while [MLflow](https://mlflow.org/) has no native search engine and is therefore often
combined with Optuna.

Keep in mind that hyperparameter optimization will not fix bad data or a bug in your code. It is best saved for one of
the last steps, when you already have a model that works and want to squeeze out a little extra performance.

<figure markdown>
![Image](../figures/hyperparameters.jpg){width="500"}
</figure>

You rarely need to optimize every hyperparameter either. Many of them have a good rule of thumb, e.g. a learning rate
of 0.001 for the Adam optimizer. This [site](https://jeffmacaluso.github.io/post/DeepLearningRulesOfThumb/) has
collected an extensive list of them, taken from the excellent [deep learning](https://www.deeplearningbook.org/) book
by Ian Goodfellow, Yoshua Bengio and Aaron Courville. In practice, I recommend finding out which hyperparameters matter
the most for your model, and spending your time on those.

## ❔ Exercises

[Exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s10_extra/exercise_files){ .md-button }

1. Start by installing optuna:

    ```bash
    uv add optuna
    ```

2. Initially we will look at the `cross_validate.py` file. It implements simple K-fold cross validation of
    a random forest on the sklearn digits dataset (a subset of MNIST). Look over the script and try to run it.

3. We will now try to write the same code in optuna. Please note that the script have a variable `OPTUNA=False`
    that you can use to change what part of the code should run. The three main concepts of optuna is

    * A trial: a single experiment

    * A study: a collection of trials

    * The objective: function to determine how "good" a trial is

    Lets start by writing the objective function, which we have already started in the script. For now you do
    not need to care about the `trial` argument, just assume that it contains the hyperparameters needed to
    define your random forest model. The output of the objective function should be a single number that we
    want to optimize. (HINT: did you remember to do K-fold crossvalidation inside your objective function?)

4. Next lets focus on the trial. Inside the `objective` function the trial should be used to suggest what
    parameters to use next. Take a look at the documentation for
    [trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html) or take a look at
    the [code examples](https://optuna.org/#code_examples) and figure out how to define the hyperparameter of the model.

5. Finally lets launch a study. It can be as simple as

    ```python
    study = optuna.create_study()
    study.optimize(objective, n_trials=100)
    ```

    but lets play around a bit with it:

    1. By default the `.optimize` method will minimize the objective (by definition the optimum of an objective
        function is at its minimum). Is the score your objective function is returning something that should
        be minimized? If not, a simple solution is to put a `-` in front of the metric. However, look through
        the documentation on how to change the **direction** of the optimization.

    2. Optuna will by default do Bayesian optimization when sampling the hyperparameters (using the
        tree-structured Parzen estimator (TPE) for suggesting new trials). However, since this example is quite
        simple, we can actually perform a full grid search. How would you do this in Optuna?

    3. Compare the performance of a single optuna run using Bayesian optimization with `n_trials=10` with a
        exhaustive grid search that have search through all hyperparameters. What is the performance/time
        trade-off for these two solutions?

6. In addition to doing Bayesian optimization, the other great part about Optuna is that it have native support
    for **Pruning** unpromising trials. Pruning refers to the user stopping trials for hyperparameter combinations
    that does not seem to lead anywhere. You may have learning rate that is so high that training is diverging or
    a neural network with too many parameters so it is just overfitting to the training data. This however begs the
    question: what constitutes an unpromising trial? This is up to you to define based on prior experimentation.

    1. Start by looking at the `fashion_trainer.py` script. It's a simple classification network for classifying
        images in the [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) dataset. Run the script
        with the default hyperparameters to get a feeling of how the training should be progressing.
        Note down the performance on the test set.

    2. Start by defining a validation set and a validation dataloader that we can use for hyperparameter optimization
        (HINT: use 5-10% of your training data).

    3. Now, adjust the script to use Optuna. The hyperparameters listed in the table below should at least be included
        in the hyperparameter search. For some we have already defined the search space but for the remaining you need to
        come up with a good range of values to investigate. When you are done integrating optuna, run a small study
        (`n_trials=3`) to check that the code is working.

        Hyperparameter                                     | Search space                                                |
        ---------------------------------------------------|-------------------------------------------------------------|
        Learning rate                                      | 1e-6 to 1e0                                                 |
        Number of output features in the second last layer | ???                                                         |
        The amount of dropout to apply                     | ???                                                         |
        Batch size                                         | ???                                                         |
        Use batch normalization or not                     | {True, False}                                               |
        (Optional) Different activations functions         | {`nn.ReLU`, `nn.Tanh`, `nn.RReLU`, `nn.LeakyReLU`, `nn.ELU`}|

    4. If implemented correctly the number of hyperparameter combinations should be at least 1000, meaning that
        we not only need Bayesian optimization but probably also need pruning to succeed. Checkout the page for
        [built-in pruners](https://optuna.readthedocs.io/en/stable/reference/pruners.html) in Optuna. Implement
        pruning in the script. I recommend using either the `MedianPruner` or the `PercentilePruner`.

    5. Re-run the study using pruning with a large number of trials (`n_trials>50`)

    6. Take a look at this
        [visualization page](https://optuna.readthedocs.io/en/latest/tutorial/10_key_features/005_visualization.html)
        for ideas on how to visualize the study you just did. Make at least two visualization of the study and
        make sure that you understand them.

    7. Pruning is great for better spending your computational budget, however it comes with a trade-off. What is
        it and what hyperparameter should one be especially careful about when using pruning?

    8. Finally, what parameter combination achieved the best performance? What is the test set performance for this
        set of parameters. Did you improve over the initial set of hyperparameters?

7. The exercises until now have focused on doing the hyperparameter searching sequentially, meaning that we test one
    set of parameters at a time. It is a fine approach because you can easily let it run for a week without any
    interaction. However, assuming that you have the computational resources to run in parallel, how do you do that?

    1. To run hyperparameter search in parallel we need a common database that all experiments can read and
        write to. We are going to use the recommended `mysql`. You do not have to understand what SQL is to
        complete this exercise, but it is [basically](https://en.wikipedia.org/wiki/SQL) a language (like python)
        for managing databases. Install mysql.

    2. Next we are going to initialize a database that we can read and write to. For this exercises we are going
        to focus on a locally stored database but it could of course also be located in the cloud.

        ```bash
        mysql -u root -e "CREATE DATABASE IF NOT EXISTS example"
        ```

        you can also do this directly in Python when calling the `create_study` command by also setting the
        `storage` and `load_if_exists=True` flags.

    3. Now we are going to create a Optuna study in our database

        ```bash
        optuna create-study --study-name "distributed-example" --storage "mysql://root@localhost/example"
        ```

    4. Change how you initialize the study to read and write to the database. Therefore, instead of doing

        ```python
        study = optuna.create_study()
        ```

        then do

        ```python
        study = optuna.load_study(
            study_name="distributed-example", storage="mysql://root@localhost/example"
        )
        ```

        where the `study_name` and `storage` should match how the study was created.

    5. For running in parallel, you can either open up an extra terminal and simply launch your script once
        per open terminal or you can use the provided `parallel_launcher.py` that will launch multiple executions
        of your script. It should be used as:

        ```bash
        python parallel_launcher.py myscript.py --num_parallel 2
        ```

    6. Finally, make sure that you can access the results

That's all on how to do hyperparameter optimization in a scalable way. If you feel like it you can try to apply these
techniques on the ongoing Rock-Paper-Scissors example, where you are free to choose what hyperparameters that you want
to use.
