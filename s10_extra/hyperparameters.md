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
optimization, and it can stop a bad training run early. [Weights & Biases](../s4_debugging_and_logging/logging.md) has a
similar feature called sweeps, while [MLflow](https://mlflow.org/) has no native search engine and is therefore often
combined with Optuna.

Keep in mind that hyperparameter optimization will not fix bad data or a bug in your code. It is best saved for one of
the last steps, when you already have a model that works and want to gain a little extra performance.

<figure markdown>
![Image](figures/hyperparameters_meme.jpg){width="500"}
</figure>

You rarely need to optimize every hyperparameter either. Many of them have a good rule of thumb, e.g. a learning rate
of 0.001 for the Adam optimizer. This [site](https://jeffmacaluso.github.io/post/DeepLearningRulesOfThumb/) has
collected an extensive list of them, taken from the excellent [deep learning](https://www.deeplearningbook.org/) book
by Ian Goodfellow, Yoshua Bengio and Aaron Courville. In practice, I recommend finding out which hyperparameters matter
the most for your model and problem, and spending your time on those.

## ❔ Exercises

[Exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s10_extra/exercise_files){ .md-button }

1. Start by installing Optuna. We also need `plotly`, which Optuna uses to make plots, `datasets` to download our
    images, and `matplotlib`. You should already have PyTorch and torchvision from the earlier modules.

    ```bash
    uv add optuna plotly datasets matplotlib
    ```

2. Before we use Optuna, let's look at the problem it solves. The `train_cifar.py` script trains a small convolutional
    network to recognize what is in a photo, e.g. a cat, a truck or a ship. The photos come from
    [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10), which has ten classes and images of only 32 x 32
    pixels. To keep the training short, the script downloads just 10,000 of the 60,000 images (the official test set)
    and makes its own split. It trains on 2,000 of them, uses another 2,000 as a validation set, and leaves the rest for
    testing at the end.

    <figure markdown>
    ![Image](figures/hyperparameters_cifar10.png){ width="800" }
    <figcaption>
    Three of the training images from each class. Some of them are hard to recognize, even for a human.
    </figcaption>
    </figure>

    The script does a *grid search*, meaning that it trains the convolutional network once for every combination of the
    values we give it. We search over two hyperparameters:

    * The learning rate: how big a step the network takes each time it updates its weights.
    * The number of channels: how many filters each convolutional layer has, i.e. how much room the network has to
        learn patterns.

    We try five values for each of them, which gives a grid of combinations.

    1. Look over the script and run it. It takes a minute or two without a GPU. How many times is the network trained,
        and which combination is the best?

        ```bash
        uv run train_cifar.py
        ```

        ??? success "Solution"

            The network is trained 5 x 5 = 25 times. The best combination should be a learning rate of 0.001 and 64
            channels, with an accuracy of around 49%. That may not sound like much, but guessing between ten classes
            only gives 10%, and we train on very few images.

    2. The script also saves a heatmap of all the results in `grid_search.png`. What happens when the learning rate is
        very small or very large? Is a larger network always better?

        ??? success "Solution"

            With the smallest learning rate the network hardly learns anything in 10 epochs, and with the largest one it
            does not learn at all and just guesses. In between, a larger network is usually better, but not always. With
            a learning rate of 0.01 the largest network does worse than the smaller ones. The best value of one
            hyperparameter therefore depends on the others, so we cannot just tune them one at a time.

            The best network also has the most channels we tried, so an even larger one might do better. You would then
            normally widen the search.

    3. The network has four more tunable hyperparameters: `dropout`, `batch_size`, `activation` and `batch_norm`. How
        many times would we need to train the network if we also tried five values for each of the first three, and
        `batch_norm` both on and off? How much longer would that take than the grid search you just ran?

        ??? success "Solution"

            It would take 5 x 5 x 5 x 5 x 5 x 2 = 6,250 training runs, so 250 times longer. If your grid search took one
            minute, this one would take more than four hours, and for a model that takes five minutes to train it would
            be three weeks. We therefore need a way to search that does not try everything.

3. Now let's see if Optuna can do better with the same number of training runs. There are three concepts you need to
    know:

    * A *trial* is a single training of the network with one set of hyperparameters.
    * A *study* is the whole search, meaning a collection of trials.
    * The *objective* is a function that takes a trial and returns the number we want to optimize, in our case the
        accuracy on the validation set.

    From now on you are going to work with three files, which need to be in the same folder:

    * `train_cifar.py`: the script you just ran. We use its `train` function, and you are going to change it when we get
        to pruning.
    * `optuna_cifar.py`: your searches with Optuna go here. We have already started on the objective function.
    * `plot_cifar.py`: we use this one at the end, to look at a search that you have saved.

    Later in the exercise, you can comment out the searches you no longer need, so you do not have to wait for them
    again.

    1. Fill in the two blanks in the objective function in `optuna_cifar.py`. They should ask the trial for a learning
        rate between 0.00001 and 0.1 and a number of channels between 4 and 64. Look through the documentation of the
        [trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html) to find out how to
        ask for a number.

        ??? success "Solution"

            ```python
            import optuna
            from train_cifar import train


            def objective(trial: optuna.Trial) -> float:
                """Objective function for Optuna to optimize."""
                lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
                channels = trial.suggest_int("channels", 4, 64, log=True)
                return train(lr=lr, channels=channels)
            ```

    2. The functions `suggest_float` and `suggest_int` both have an argument called `log`. What does it do, and why is
        it a good idea to use `log=True` for the learning rate?

        ??? success "Solution"

            It makes Optuna pick the values on a logarithmic scale. Without it, all values between 0.00001 and 0.1 are
            equally likely at the start, meaning that 90% of them are above 0.01. With `log=True`, a value between
            0.0001 and 0.001 is just as likely as one between 0.01 and 0.1, so we also get to try the small learning
            rates. The same goes for the channels, where going from 4 to 8 usually matters more than going from 60 to
            64.

    3. Next, add the four remaining hyperparameters to your objective function. For some of them we have already defined
        the search space, but for the rest you need to come up with a good range of values yourself. Note that not
        all of them are numbers, so you also need `suggest_categorical`.

        Hyperparameter | What it does                                              | Search space                      |
        ---------------|-----------------------------------------------------------|-----------------------------------|
        `dropout`      | Share of neurons that are randomly turned off in training | ???                               |
        `batch_size`   | Number of images the network sees before each step        | ???                               |
        `batch_norm`   | Whether to normalize the values inside the network        | True, False                       |
        `activation`   | The activation function after each layer                  | ReLU, Tanh, RReLU, LeakyReLU, ELU |

        ??? success "Solution"

            Your ranges for `dropout` and `batch_size` may be different, but dropout is rarely higher than 0.5:

            ```python
            def objective(trial: optuna.Trial) -> float:
                """Objective function for Optuna to optimize."""
                return train(
                    lr=trial.suggest_float("lr", 1e-5, 1e-1, log=True),
                    channels=trial.suggest_int("channels", 4, 64, log=True),
                    dropout=trial.suggest_float("dropout", 0.0, 0.5),
                    batch_size=trial.suggest_categorical("batch_size", [16, 32, 64, 128, 256]),
                    batch_norm=trial.suggest_categorical("batch_norm", [True, False]),
                    activation=trial.suggest_categorical("activation", ["ReLU", "Tanh", "RReLU", "LeakyReLU", "ELU"]),
                )
            ```

            These are not the only things you can tune. You could also transform the training images, e.g. flip some of
            them, and let Optuna choose how many.

    4. Create a study and run 25 trials, which is the same number of training runs as in the grid search we did in the
        previous exercise. Optuna minimizes the objective by default. Is that what we want? If not, look at the
        documentation of
        [create_study](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.create_study.html) to find out
        how to change it. Then print `study.best_value` and `study.best_params` to see the best accuracy and the
        hyperparameters that gave it. Did Optuna find a better combination than the grid search?

        ??? success "Solution"

            We want the accuracy to be as high as possible, so we need to maximize it:

            ```python
            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=25)
            print(study.best_value, study.best_params)
            ```

            Optuna should usually find a better combination than the grid search, with an accuracy of around 51-58%
            compared to 49%. Both trained the network 25 times, but Optuna could also change the four other
            hyperparameters.

            Keep in mind that a small difference can just be luck. With only 2,000 validation images, an accuracy around
            50% is uncertain by about 2 percentage points. If you have little data,
            [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) gives a more reliable
            number, because it is an average over several splits of the data, but you then need to train the network
            several times in every trial.

    5. To really see what Optuna learns, let's give it more trials. The part of Optuna that picks the next values is
        called a [*sampler*](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html). The default one is
        `TPESampler`, which does the Bayesian optimization we mentioned in the beginning, after picking the first 10
        trials at random (`n_startup_trials=10`). Run two new studies with 50 trials each: one as before, and one with
        `sampler=optuna.samplers.RandomSampler()`, which picks every value at random. Give each study a `study_name`.
        Without a GPU, this takes around 10-15 minutes, so it is a good time for a drink. Then make these two
        [plots](https://optuna.readthedocs.io/en/stable/reference/visualization/index.html), save them with e.g.
        `figure.write_html("history.html")` and open them in your browser:

        * `plot_optimization_history` with both studies. Look at the dots, and not only at the lines. What is the
            difference between the two?
        * `plot_contour` of the learning rate and the channels for the study from Optuna. It is similar to the heatmap
            from the grid search, and each dot is a trial. Where are most of them?

        ??? success "Solution"

            ```python
            optuna_study = optuna.create_study(study_name="Optuna", direction="maximize")
            optuna_study.optimize(objective, n_trials=50)

            random_study = optuna.create_study(
                study_name="Random", direction="maximize", sampler=optuna.samplers.RandomSampler()
            )
            random_study.optimize(objective, n_trials=50)

            figure = optuna.visualization.plot_optimization_history([optuna_study, random_study])
            figure.write_html("history.html")
            figure = optuna.visualization.plot_contour(optuna_study, params=["lr", "channels"])
            figure.write_html("contour.html")
            ```

            The first 10 trials are random in both studies. After that, most of the trials from Optuna beat the grid
            search, while only around one in ten of the random ones do.

            In the contour plot, darker means a higher accuracy, and most of the dots should be in the dark area. This
            is the strength of Optuna: it spends its time on values that work well. It usually also ends up with the
            best network, but not every time, because the random search can be lucky.

4. Until now we have trained every network to the end, even when it was clear early on that it would never be good.
    Optuna can stop such a trial early, which is called *pruning*.

    This can make a big difference. When the authors of Optuna spent four hours tuning a database, they got through
    937 trials with pruning, but only 39 without (see section 6 of [their paper](https://arxiv.org/pdf/1907.10902)).
    Let's see what it can do for our network.

    1. To decide if a trial should stop, Optuna has to follow the accuracy during the training. Add an optional argument
        called `trial` to the `train` function in `train_cifar.py`. After every epoch, the function should report the
        accuracy to Optuna, and stop if Optuna says so. The example in
        [this tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html)
        shows how to do it.

        ??? success "Solution"

            Add `import optuna` at the top of the script and `trial: optuna.Trial | None = None` as the last argument of
            `train`. Then change the training loop to:

            ```python
            for epoch in range(epochs):
                model.train()
                for img, target in train_dataloader:
                    img, target = img.to(DEVICE), target.to(DEVICE)
                    optimizer.zero_grad()
                    y_pred = model(img)
                    loss = loss_fn(y_pred, target)
                    loss.backward()
                    optimizer.step()

                if trial is not None:
                    trial.report(evaluate(model, val_set), epoch)
                    if trial.should_prune():
                        raise optuna.TrialPruned
            ```

    2. Change your objective function such that it sends the trial to `train`. It should also train for 20 epochs
        instead of 10, because pruning saves more time when the training is long. Then run two studies with 30 trials
        each: one with the pruner `optuna.pruners.NopPruner()`, which never stops a trial, and one with
        `optuna.pruners.MedianPruner()`, which Optuna also uses if you do not choose a pruner. Give both studies a new
        `optuna.samplers.TPESampler(seed=42)`, such that they start with the same 10 random trials and the comparison is
        fair. Measure how long each study takes, and print the best accuracy and hyperparameters. Finally, use
        `plot_intermediate_values` to save a plot of the study with pruning, which we need in the next step. Without a
        GPU, this takes around 10-15 minutes. What do you gain from pruning?

        ??? success "Solution"

            Add `epochs=20` and `trial=trial` to the call to `train` in your objective function. Then:

            ```python
            import time

            for pruner in [optuna.pruners.NopPruner(), optuna.pruners.MedianPruner()]:
                start = time.time()
                sampler = optuna.samplers.TPESampler(seed=42)
                study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
                study.optimize(objective, n_trials=30)
                print(f"{time.time() - start:.0f} seconds", study.best_value, study.best_params)

            # the last study is the one with pruning
            optuna.visualization.plot_intermediate_values(study).write_html("pruning.html")
            ```

            The study with pruning should take around half the time, but this varies a lot from search to search. Its
            best network may be a bit better or worse, because there is some luck in every search. You can spend the
            time you saved on more trials.

    3. Let's see which trials were stopped. Open your plot, where each line is the accuracy of one trial during the
        training. How do you think the `MedianPruner` decides when to stop a trial? The name is a hint.

        ??? success "Solution"

            It stops a trial if its best accuracy so far is lower than the median of the earlier trials at the same
            epoch, where only the trials that ran to the end count. The short lines are the trials that were stopped,
            and a single dot is a trial that was stopped after the first epoch. The first five trials always run to the
            end (`n_startup_trials=5`), because Optuna needs something to compare with.

5. Until now, every study has only been kept in memory, so it is gone as soon as your script ends. If we save it to a
    file instead, we can continue the search later, or run it in several terminals at once.

    1. Save a new study called `cifar` to a file called `optuna.log`, using the `JournalStorage` from
        [this tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html). Use
        `load_if_exists=True` and run 5 trials. Then run the script a second time. How many trials does the study have
        now?

        ??? note "Windows users"

            Without WSL, you may get the error "A required privilege is not held by the client". If so, create the
            storage like this instead:

            ```python
            from optuna.storages.journal import JournalFileOpenLock

            lock = JournalFileOpenLock("optuna.log")
            storage = JournalStorage(JournalFileBackend("optuna.log", lock_obj=lock))
            ```

        ??? success "Solution"

            ```python
            from optuna.storages import JournalStorage
            from optuna.storages.journal import JournalFileBackend

            storage = JournalStorage(JournalFileBackend("optuna.log"))
            study = optuna.create_study(
                study_name="cifar", direction="maximize", storage=storage, load_if_exists=True
            )
            study.optimize(objective, n_trials=5)
            print(len(study.trials), study.best_value)
            ```

            It has 10 trials. With `load_if_exists=True`, Optuna continues with the study that is already in the file.
            Without it you get an error, because the name is taken.

    2. You rarely start a search knowing nothing. Maybe you have already found good hyperparameters, or read about them
        in a paper. Use `study.enqueue_trial`, which takes a dictionary of hyperparameters, to make Optuna try the best
        ones from the previous exercise first. Give the study a new name, such that it starts from the beginning.

        ??? success "Solution"

            Add this before `study.optimize`, with your own values:

            ```python
            best = {
                "lr": 0.001,
                "channels": 64,
                "dropout": 0.2,
                "batch_size": 32,
                "batch_norm": True,
                "activation": "ReLU",
            }
            study.enqueue_trial(best, skip_if_exists=True)
            ```

            The search now starts from good hyperparameters instead of random ones. `skip_if_exists=True` makes sure
            that the same values are not added again when you continue the study.

    3. Now run the script in two terminals at the same time, with 15 trials in each. Without a GPU, this takes around
        5-10 minutes. What happens to the study? If you set a `seed` in the sampler, why should it not be the same in
        both terminals?

        ??? success "Solution"

            Both terminals add their trials to the same study and learn from each other's results. With the same seed
            they would start by picking the same random values, so you would do the same work twice. The two terminals
            share your computer, so do not expect it to be twice as fast.

            A file works well for one computer. To search on several computers at once, Optuna recommends a database
            that all of them can reach, e.g. PostgreSQL or MySQL.

    4. The study is saved in `optuna.log`, so you can make plots of it without running the search again. Fill in
        the storage and the name of your study in `plot_cifar.py`, such that it loads the study. Which hyperparameters
        mattered the most, and which values of them worked well? Find two of Optuna's plots that can answer this, and
        fill them in too.

        ??? success "Solution"

            Use the same `storage` as before, and the name of your own study:

            ```python
            import optuna
            from optuna.storages import JournalStorage
            from optuna.storages.journal import JournalFileBackend

            if __name__ == "__main__":
                storage = JournalStorage(JournalFileBackend("optuna.log"))
                study = optuna.load_study(study_name="cifar_best", storage=storage)

                # which hyperparameters mattered the most?
                figure = optuna.visualization.plot_param_importances(study)
                figure.write_html("importance.html")

                # which values of them worked well?
                figure = optuna.visualization.plot_slice(study)
                figure.write_html("values.html")
            ```

            The ranking changes from search to search, but the learning rate is usually near the top, together with the
            number of channels or `dropout`. In our tests, the best networks usually had a learning rate around 0.001,
            more than 50 channels and `batch_norm` turned on.

            Still, `batch_norm` often gets a low score. That does not mean it is useless, only that the others changed
            the accuracy even more.

    5. Finally, let's find out how good your best network really is. At the end of `plot_cifar.py`, train it
        again with `study.best_params`, and use the `test` argument of `train` to test it on images that it has never
        seen. Is the accuracy the same as `study.best_value`? And why should we not use the test images during the
        search?

        ??? success "Solution"

            ```python
            from train_cifar import train

            print(study.best_value, train(**study.best_params, epochs=20, test=True))
            ```

            The accuracy on the test images is usually a bit lower. We picked the best of many trials, so its accuracy
            on the validation images is partly luck. If we also used the test images during the search, or kept tuning
            after testing, the same would happen to them, and we would have no images left to tell us how good the
            network really is.

            In a real project, you would first train the best network on more images and for longer. We kept both small
            to save time.

    6. (Optional) Do you want to follow a search while it is running? The Optuna dashboard shows the plots from this
        module and updates them live. Start it with the command below, and open <http://localhost:8080> in your browser.

        ```bash
        uvx optuna-dashboard optuna.log
        ```

## 🧠 Knowledge check

1. What is the difference between grid search, random search and Bayesian optimization, and when would you use each of
    them?

    ??? success "Solution"

        * Grid search tries every combination of the values you have chosen. It works well for one or two
            hyperparameters, but the number of combinations grows quickly when you add more.
        * Random search picks the values at random. It handles many hyperparameters better than a grid, and it is easy
            to run on many computers at once, because the trials do not depend on each other.
        * Bayesian optimization uses the earlier trials to decide what to try next. It is usually the best choice when
            every training run is expensive, so you can only afford a limited number of them.

2. When does pruning save you a lot of time, and when should you be careful with it?

    ??? success "Solution"

        It helps the most when the training is long and you can see early on that a run is bad. Be careful when good
        runs can start slowly, e.g. because of a small learning rate, since they may be stopped too early. You can then
        use `MedianPruner(n_warmup_steps=5)`, which never stops a trial in the first 5 epochs. Pruning also needs
        results along the way, so it does not work for a model that only gives you a result at the very end.

This ends the module on hyperparameter optimization. Now try the same on your own model: search on a validation set, and
save the test set for the very end. If you want to log every trial to W&B, use the
[callback on OptunaHub](https://hub.optuna.org/callbacks/wandb/), because the older one in `optuna-integration` is
deprecated. Also keep an eye on [Rustuna](https://github.com/optuna/rustuna), a faster version of Optuna written in
Rust. It is still experimental and does not support pruning yet, so I recommend sticking with Optuna for now.
