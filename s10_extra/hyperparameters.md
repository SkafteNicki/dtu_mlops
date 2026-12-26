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

1. Start by installing Optuna and its dashboard. We also need [plotly](https://plotly.com/python/), which Optuna uses to
    make plots, and scikit-learn, where we get our data from:

    ```bash
    uv add optuna optuna-dashboard plotly scikit-learn
    ```

2. Before we use Optuna, let's look at the problem it solves. The `train_digits.py` script trains a small neural network
    to recognize handwritten digits from the
    [digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). It looks
    like MNIST but is much smaller, with only 1,797 images of 8 x 8 pixels. The script does a *grid search*, meaning
    that it trains the network once for every combination of the values we give it. The two hyperparameters are:

    * The learning rate: how big a step the network takes each time it updates its weights.
    * The hidden size: the number of neurons in the hidden layer, i.e. how much room the network has to learn patterns.

    We try five values for each of them.

    1. Look over the script and run it. How many times is the network trained, and which combination is the best?

        ```bash
        uv run train_digits.py
        ```

        ??? success "Solution"

            The network is trained 5 x 5 = 25 times. The best combination should be a learning rate of 0.01 and a hidden
            size of 256. Several others are so close that the winner may be different on your computer.

    2. The script also saves a map of all the results in `grid_search.png`. What happens when the learning rate is very
        small or very large? Is a larger network always better?

        ??? success "Solution"

            With the smallest learning rate the network hardly learns anything in 10 epochs, and the small networks end
            up at around 10%, which is the same as guessing between ten digits. The two largest learning rates both work
            well. A larger network helps when the learning rate is small, but with a learning rate of 0.01 the smallest
            network is about as good as the largest.

    3. The network has four more hyperparameters: `dropout`, `batch_size`, `activation` and `batch_norm`. How many times
        would we need to train the network if we also tried five values for each of the first three, and `batch_norm`
        both on and off? How much longer would that take than the grid search you just ran?

        ??? success "Solution"

            It would take 5 x 5 x 5 x 5 x 5 x 2 = 6250 trainings, so 250 times longer. That is still possible for a
            network this small, but for a model that takes five minutes to train it would be three weeks. We therefore
            need a way to search that does not try everything.

3. Now let's see if Optuna can do better with the same number of trainings. There are three concepts you need to know:

    * A *trial* is a single training of the network with one set of hyperparameters.
    * A *study* is the whole search, meaning a collection of trials.
    * The *objective* is a function that takes a trial and returns the number we want to optimize, in our case the
        accuracy on the validation set.

    Create a new script for this exercise. Do not call it `optuna.py`, because Python will then import your own script
    instead of the package.

    1. Write the objective function. It should ask the trial for a learning rate between 0.00001 and 0.1 and a hidden
        size between 32 and 512, and return the accuracy from the `train` function in `train_digits.py`. Look through the
        documentation of the
        [trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html) to find out how to
        ask for a number.

        ??? success "Solution"

            ```python
            import optuna
            from train_digits import train


            def objective(trial):
                lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
                hidden_size = trial.suggest_int("hidden_size", 32, 512, log=True)
                return train(lr=lr, hidden_size=hidden_size)
            ```

    2. The functions `suggest_float` and `suggest_int` both have an argument called `log`. What does it do, and why is
        it a good idea to use `log=True` for the learning rate?

        ??? success "Solution"

            Without it, all values between 0.00001 and 0.1 are equally likely to begin with, meaning that 90% of them
            are above 0.01. With `log=True`, a value between 0.0001 and 0.001 is just as likely as one between 0.01 and
            0.1, so we also get to try the small learning rates.

    3. Next, add the four remaining hyperparameters to your objective function. For some of them we have already defined
        the search space, but for the rest you need to come up with a good range of values yourself.

        Hyperparameter | What it does                                              | Search space                      |
        ---------------|-----------------------------------------------------------|-----------------------------------|
        `dropout`      | Share of neurons that are randomly turned off in training | ???                               |
        `batch_size`   | Number of images the network sees before each step        | ???                               |
        `batch_norm`   | Whether to normalize the values inside the network        | True, False                       |
        `activation`   | The activation function between the layers                | ReLU, Tanh, RReLU, LeakyReLU, ELU |

        ??? success "Solution"

            Your ranges for `dropout` and `batch_size` may be different, but dropout is rarely higher than 0.5:

            ```python
            def objective(trial):
                return train(
                    lr=trial.suggest_float("lr", 1e-5, 1e-1, log=True),
                    hidden_size=trial.suggest_int("hidden_size", 32, 512, log=True),
                    dropout=trial.suggest_float("dropout", 0.0, 0.5),
                    batch_size=trial.suggest_categorical("batch_size", [16, 32, 64, 128, 256]),
                    batch_norm=trial.suggest_categorical("batch_norm", [True, False]),
                    activation=trial.suggest_categorical("activation", ["ReLU", "Tanh", "RReLU", "LeakyReLU", "ELU"]),
                )
            ```

    4. Create a study and run 25 trials, which is the same number of trainings as in the grid search we did in the
        previous exercise. Optuna minimizes the objective by default. Is that what we want? If not, look at the
        documentation of
        [create_study](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.create_study.html) to find out
        how to change it. Print the best accuracy and the hyperparameters that gave it.

        ??? success "Solution"

            We want the accuracy to be as high as possible, so we need to maximize it:

            ```python
            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=25)
            print(study.best_value, study.best_params)
            ```

            The direction depends on the objective. We want a high accuracy, but if the function returned the loss
            instead, e.g. the cross-entropy, we would want to minimize it.

    5. Did Optuna find a better combination than the grid search? It helps to know that the first 10 trials are random,
        such that Optuna has something to learn from. This is how the default method, called `TPESampler`, works. You
        can find the other methods in
        [this table](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html).

        ??? success "Solution"

            Optuna should find a better combination, with an accuracy of around 97-98% compared to 96% for the grid
            search. Both trained the network 25 times, but Optuna searched through six hyperparameters instead of two.
            That alone helps, so even one of the random trials may beat the grid. Keep in mind that the validation
            set only has around 360 images, so one percentage point is just three or four images.

    6. Let's see where Optuna searched. Use
        [plot_contour](https://optuna.readthedocs.io/en/stable/reference/visualization/generated/optuna.visualization.plot_contour.html)
        to draw the same map of the learning rate and the hidden size as in the previous exercise. Save it with
        `figure.write_html("contour.html")` and open the file in your browser. Each dot is a trial. Where are most of
        them?

        ??? success "Solution"

            ```python
            figure = optuna.visualization.plot_contour(study, params=["lr", "hidden_size"])
            figure.write_html("contour.html")
            ```

            Darker means a higher accuracy, and most of the dots should be in the dark area. The grid search spent just
            as much time on the bad combinations as on the good ones, while Optuna mostly tries values close to those
            that already worked well.

    7. To really see what Optuna learns, let's give it more trials. Run two new studies with 100 trials each: one as
        before, and one with `sampler=optuna.samplers.RandomSampler()`, which picks every value at random. Give each
        study a `study_name` and draw them in the same plot with
        [plot_optimization_history](https://optuna.readthedocs.io/en/stable/reference/visualization/generated/optuna.visualization.plot_optimization_history.html).
        What is the difference between the two?

        ??? success "Solution"

            ```python
            optuna_study = optuna.create_study(study_name="Optuna", direction="maximize")
            optuna_study.optimize(objective, n_trials=100)

            random_study = optuna.create_study(
                study_name="Random", direction="maximize", sampler=optuna.samplers.RandomSampler()
            )
            random_study.optimize(objective, n_trials=100)

            figure = optuna.visualization.plot_optimization_history([optuna_study, random_study])
            figure.write_html("history.html")
            ```

            The first 10 trials are random in both studies. After that, most of the trials from Optuna get a high
            accuracy, while the random ones keep jumping up and down. The best trials are still close to each other,
            because a lucky guess gets you far on a problem this easy.

4. In addition to doing Bayesian optimization, the other great part about Optuna is that it have native support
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

5. The exercises until now have focused on doing the hyperparameter searching sequentially, meaning that we test one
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
