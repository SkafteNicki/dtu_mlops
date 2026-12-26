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
the last steps, when you already have a model that works and want to gain a little extra performance.

<figure markdown>
![Image](../figures/hyperparameters.jpg){width="500"}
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
    pixels. To keep the training short, the script downloads just 10,000 of the 60,000 images. It trains on 2,000 of
    them, uses another 2,000 as a validation set, and leaves the rest for testing at the end.

    <figure markdown>
    ![Image](../figures/cifar10.png){ width="800" }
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

    Create a new script called `optuna_cifar.py` in the same folder as `train_cifar.py`. Do not call it `optuna.py`,
    because Python will then import your own script instead of the package. Later in the exercise, you can comment out
    the searches you no longer need, so you do not have to wait for them again.

    1. Write the objective function. It should ask the trial for a learning rate between 0.00001 and 0.1 and a number
        of channels between 4 and 64, and return the accuracy from the `train` function in `train_cifar.py`. Look
        through the documentation of the
        [trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html) to find out how to
        ask for a number.

        ??? success "Solution"

            ```python
            import optuna
            from train_cifar import train


            def objective(trial):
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
        the search space, but for the rest you need to come up with a good range of values yourself. P.S. Not all of
        them are numbers, so you also need `suggest_categorical`.

        Hyperparameter | What it does                                              | Search space                      |
        ---------------|-----------------------------------------------------------|-----------------------------------|
        `dropout`      | Share of neurons that are randomly turned off in training | ???                               |
        `batch_size`   | Number of images the network sees before each step        | ???                               |
        `batch_norm`   | Whether to normalize the values inside the network        | True, False                       |
        `activation`   | The activation function after each layer                  | ReLU, Tanh, RReLU, LeakyReLU, ELU |

        ??? success "Solution"

            Your ranges for `dropout` and `batch_size` may be different, but dropout is rarely higher than 0.5:

            ```python
            def objective(trial):
                return train(
                    lr=trial.suggest_float("lr", 1e-5, 1e-1, log=True),
                    channels=trial.suggest_int("channels", 4, 64, log=True),
                    dropout=trial.suggest_float("dropout", 0.0, 0.5),
                    batch_size=trial.suggest_categorical("batch_size", [16, 32, 64, 128, 256]),
                    batch_norm=trial.suggest_categorical("batch_norm", [True, False]),
                    activation=trial.suggest_categorical("activation", ["ReLU", "Tanh", "RReLU", "LeakyReLU", "ELU"]),
                )
            ```

            These are not the only hyperparameters, and later you are going to add one of your own.

    4. Create a study and run 25 trials, which is the same number of training runs as in the grid search we did in the
        previous exercise. Optuna minimizes the objective by default. Is that what we want? If not, look at the
        documentation of
        [create_study](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.create_study.html) to find out
        how to change it. Then print `study.best_value` and `study.best_params` to see the best accuracy and the
        hyperparameters that gave it.

        ??? success "Solution"

            We want the accuracy to be as high as possible, so we need to maximize it:

            ```python
            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=25)
            print(study.best_value, study.best_params)
            ```

            The direction depends on the objective. We want a high accuracy, but if the function returned the loss
            instead, e.g. the cross-entropy, we would want to minimize it.

    5. Did Optuna find a better combination than the grid search? The part of Optuna that picks the next values is
        called a *sampler*. The default one is `TPESampler`, which picks the first 10 trials at random
        (`n_startup_trials=10`), such that it has something to learn from. You can find the other samplers in
        [this table](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html).

        ??? success "Solution"

            Optuna should find a better combination, with an accuracy of around 51-58% compared to 49% for the grid
            search. Both trained the network 25 times, but Optuna could also change the four other hyperparameters, so
            one of its random trials may already beat the grid.

    6. Let's see where Optuna searched. Optuna has functions for many kinds of plots, which you can see on
        [this page](https://optuna.readthedocs.io/en/stable/reference/visualization/index.html). Use `plot_contour` to
        draw a similar map of the learning rate and the channels as in the previous exercise. Save it with
        `figure.write_html("contour.html")` and open the file in your browser. The study is only kept in memory, so add
        the plot to the end of your script and run it again (the results will be a little different this time). Each dot
        is a trial. Where are most of them?

        ??? success "Solution"

            ```python
            figure = optuna.visualization.plot_contour(study, params=["lr", "channels"])
            figure.write_html("contour.html")
            ```

            Darker means a higher accuracy, and most of the dots should be in the dark area. The grid search spent just
            as much time on the bad combinations as on the good ones, while Optuna mostly tries values close to those
            that already worked well.

    7. To really see what Optuna learns, let's give it more trials. Run two new studies with 50 trials each: one as
        before, and one with `sampler=optuna.samplers.RandomSampler()`, which picks every value at random. Give each
        study a `study_name` and draw them in the same plot with `plot_optimization_history`. Without a GPU, this takes
        around 10-15 minutes, so it is a good time for a drink. Look at the dots, and not only at the lines. What is
        the difference between the two?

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
            ```

            The first 10 trials are random in both studies. After that, most of the trials from Optuna beat the grid
            search, while only around one in ten of the random ones do. This is the strength of Optuna: it spends its
            time on values that work well. It usually also ends up with the best network, but not every time, because
            the random search can be lucky.

4. Until now we have trained every network to the end, even when it was clear early on that it would never be good.
    Optuna can stop such a trial early, which is called *pruning*.

    This can make a big difference. When the authors of Optuna spent four hours tuning a database, they got through
    [937 trials with pruning](https://arxiv.org/abs/1907.10902), but only 39 without. Let's see what it can do for our
    network.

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
                    optimizer.zero_grad()
                    loss = loss_fn(model(img.to(DEVICE)), target.to(DEVICE))
                    loss.backward()
                    optimizer.step()

                if trial is not None:
                    trial.report(accuracy(model, val_set), epoch)
                    if trial.should_prune():
                        raise optuna.TrialPruned
            ```

    2. Change your objective function such that it sends the trial to `train`. It should also train for 20 epochs
        instead of 10, because pruning saves more time when the training is long. Then run two studies with 30 trials
        each: one with the pruner `optuna.pruners.NopPruner()`, which never stops a trial, and one with
        `optuna.pruners.MedianPruner()`, which Optuna also uses if you do not choose a pruner. Measure how long each
        study takes, and print the best accuracy and hyperparameters. Finally, use `plot_intermediate_values` to save a
        plot of the study with pruning, which we need in the next step. Without a GPU, this takes around 10-15 minutes.
        What do you gain from pruning?

        ??? success "Solution"

            Add `epochs=20` and `trial=trial` to the call to `train` in your objective function. Then:

            ```python
            import time

            for pruner in [optuna.pruners.NopPruner(), optuna.pruners.MedianPruner()]:
                start = time.time()
                study = optuna.create_study(direction="maximize", pruner=pruner)
                study.optimize(objective, n_trials=30)
                print(f"{time.time() - start:.0f} seconds", study.best_value, study.best_params)

            # the last study is the one with pruning
            optuna.visualization.plot_intermediate_values(study).write_html("pruning.html")
            ```

            The study with pruning should only take around half the time. Its best network may be a bit better or worse,
            because there is some luck in every search. You can spend the time you saved on more trials, and the longer
            you search, the more this pays off.

    3. Let's see which trials were stopped. Open your plot, where each line is the accuracy of one trial during the
        training. How do you think the `MedianPruner` decides when to stop a trial? The name is a hint.

        ??? success "Solution"

            It stops a trial if its best accuracy so far is lower than the median of the earlier trials at the same
            epoch, where only the trials that ran to the end count. The short lines are the trials that were stopped,
            and a single dot is a trial that was stopped after the first epoch. The first five trials always run to the
            end (`n_startup_trials=5`), because Optuna needs something to compare with.

    4. Many of the trials were probably stopped after only one epoch. What can go wrong when we stop them that early,
        and which hyperparameter should you be especially careful with?

        ??? success "Solution"

            Some trials start slowly but end up good, and those may be stopped too early. Be careful with the learning
            rate, because a small one makes a slow start but may catch up later. To give all trials some time, you can
            use e.g. `MedianPruner(n_warmup_steps=5)`, which never stops a trial in the first 5 epochs.

5. Until now, every study has only been kept in memory, so it is gone as soon as your script ends. If we save it to a
    file instead, we can continue the search later, or run it in several terminals at once.

    1. Save a new study called `cifar` to a file called `optuna.log`, using the `JournalStorage` from
        [this tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html). Use
        `load_if_exists=True` and run 5 trials. Then run the script a second time. How many trials does the study have
        now?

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
            best = {"lr": 0.001, "channels": 64, "dropout": 0.2}
            best |= {"batch_size": 32, "batch_norm": True, "activation": "ReLU"}
            study.enqueue_trial(best, skip_if_exists=True)
            ```

            The search now starts from a good network instead of a random one, and it can only get better from there.
            `skip_if_exists=True` makes sure that the same values are not added again when you continue the study.

    3. Now run the script in two terminals at the same time. What happens to the study? If you set a `seed` in the
        sampler, why should it not be the same in both terminals?

        ??? success "Solution"

            Both terminals add their trials to the same study and learn from each other's results. With the same seed
            they would start by picking the same random values, so you would do the same work twice. The two terminals
            share your computer, so do not expect it to be twice as fast.

            A file works well for one computer. To search on several computers at once, you need a database that all of
            them can reach, and Optuna recommends e.g. PostgreSQL or MySQL.

    4. (Optional) Do you want to follow a search while it is running? The Optuna dashboard shows the plots from this
        module and updates them live. Start it with the command below, and open <http://localhost:8080> in your browser.

        ```bash
        uvx optuna-dashboard optuna.log
        ```

6. Now it is your turn to improve the network. Until now I have told you which hyperparameters to search over, but
    coming up with them yourself is an important part of the job.

    1. Look at the images from exercise 2 and at the `train` function. What could make the network better? Come up with
        at least one new hyperparameter, guess what its best value is, and add it to both `train` and your objective
        function. You could change the training images with one of the
        [transforms from torchvision](https://docs.pytorch.org/vision/stable/transforms.html), or change something in
        the network or the training. Make sure that the search space includes a value that turns your idea off, such
        that Optuna can also tell you that it does not help.

        ??? success "Solution"

            Here are two ideas that clearly improve the network:

            * Flip some of the images. A cat facing left is just as much a cat as one facing right, so the network gets
                new examples for free.
            * Lower the learning rate during the training. The network takes big steps in the beginning, when it has a
                lot to learn, and small ones at the end, when it only needs the last adjustments.

            Each of them gives around 3 percentage points when we train for 40 epochs, and together they give around 6.
            Not every idea helps. Rotating the images by up to 45 degrees made the network worse in our tests, because
            you rarely see a truck standing on its nose.

            To try both, add the arguments `flip: float = 0.0` and `lr_decay: bool = False` to `train`, and change the
            training loop:

            ```python
            from torchvision.transforms import v2

            flip_image = v2.RandomHorizontalFlip(flip)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            for epoch in range(epochs):
                model.train()
                for img, target in train_dataloader:
                    img = torch.stack([flip_image(i) for i in img])
                    ...  # the same as before
                if lr_decay:
                    scheduler.step()
            ```

            We flip the images one at a time, because otherwise the whole batch is flipped in the same way. In the
            objective function, add:

            ```python
            flip=trial.suggest_float("flip", 0.0, 0.5),
            lr_decay=trial.suggest_categorical("lr_decay", [True, False]),
            ```

    2. Let Optuna search with 30 trials and pruning, and do the same with the `RandomSampler`. Save both studies in your
        file, such that you can make plots without running the search again. Without a GPU, this takes around 10
        minutes. How well did Optuna do compared to random search?

        ??? success "Solution"

            ```python
            for name, sampler in [
                ("Optuna", optuna.samplers.TPESampler()),
                ("Random", optuna.samplers.RandomSampler()),
            ]:
                study = optuna.create_study(
                    study_name=name, direction="maximize", sampler=sampler, storage=storage, load_if_exists=True
                )
                study.optimize(objective, n_trials=30)
            ```

            Then make the plot in a new script, which needs the same imports and the same `storage` as before:

            ```python
            studies = [optuna.load_study(study_name=name, storage=storage) for name in ("Optuna", "Random")]
            figure = optuna.visualization.plot_optimization_history(studies)
            figure.write_html("challenge.html")
            ```

            Optuna should usually find the better network, in our tests around four out of five times. The plot has
            fewer dots than the one in exercise 3, because it does not show the trials that were stopped early.

    3. Which hyperparameters mattered the most, and which values of your own one worked well? Use
        `plot_param_importances` and `plot_slice` on the study from Optuna. Was your guess close?

        ??? success "Solution"

            ```python
            study = studies[0]
            optuna.visualization.plot_param_importances(study).write_html("importance.html")
            optuna.visualization.plot_slice(study, params=["flip", "lr_decay"]).write_html("slice.html")
            ```

            It changes from search to search, but the learning rate, the number of channels and `dropout` are often at
            the top. Our own two often get a low score. That does not mean they are useless, only that the others
            changed the accuracy even more. In our tests, the best networks usually had `lr_decay` turned on and flipped
            around 20-50% of the images.

    4. Finally, let's find out if your idea really works. Train the best network with your hyperparameter and with it
        turned off, for 40 epochs and with three different seeds each. Use `test=True` to get the accuracy on the test
        images. Why do we not just compare the best accuracies from the search?

        ??? success "Solution"

            ```python
            best = study.best_params
            for name, params in [("with", best), ("without", {**best, "flip": 0.0, "lr_decay": False})]:
                scores = [train(**params, epochs=40, seed=seed, test=True) for seed in (1, 2, 3)]
                print(f"{name} our ideas: {sum(scores) / 3:.3f}")
            ```

            With our two ideas, the accuracy on the test images should be higher. In our tests it was around 7
            percentage points on average, but anything from 2 to 13 for a single search. The best accuracy from a search
            is not a fair comparison, because it belongs to the luckiest of 30 trials. Even the same network gets a
            slightly different accuracy with every seed, so we take the average of three, on images that the search has
            never seen.

            Did your idea not help? That is just as useful to know, and it is how most ideas end.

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
        runs can start slowly, e.g. with a small learning rate, because they may be stopped before they get the chance
        to catch up. Pruning also needs results along the way, so it does not work for a model that only gives you a
        result at the very end.

3. Your model takes a week to train, so you cannot afford to train it 50 times. How could you still find good
    hyperparameters?

    ??? success "Solution"

        There are several ways, and you can combine them:

        * Search with a small part of the data or a smaller model, and only train the full model with the best values.
            They may not be perfect for the full model, but they are usually a good place to start.
        * Stop the bad runs early with pruning.
        * Start from values that worked for others on a similar problem, and only search over the few hyperparameters
            that matter the most.

4. A colleague wants to train the best model from your search again and get the same result. What do they need from
    you?

    ??? success "Solution"

        The best hyperparameters are not enough. They also need the same version of the code, the data and the packages,
        and the same random seed. This is why it is a good idea to log every trial in a tool like W&B, just like any
        other experiment.

This ends the module on hyperparameter optimization. If you want to go further, take a look at OptunaHub, where people
share samplers, pruners and other extensions. It is also the place to go if you want to log every trial to W&B. Many
guides use the `WeightsAndBiasesCallback` from the `optuna-integration` package, but that one is deprecated and will be
removed in Optuna 6, so use [the version on OptunaHub](https://hub.optuna.org/callbacks/wandb/) instead. Finally, keep an
eye on [Rustuna](https://github.com/optuna/rustuna), a faster version of Optuna written in Rust by the people behind
Optuna. It is still very experimental and does not support pruning yet, so I recommend sticking with Optuna for now.
