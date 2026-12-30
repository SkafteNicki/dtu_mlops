![Logo](../figures/icons/pytorch.png){ align=right width="130"}

# Deep Learning Software

---

!!! info "Core Module"

Since its breakthrough in 2012, deep learning has revolutionized various aspects of our lives, from Google Translate and
driverless cars to personal assistants and protein engineering. It is transforming nearly every sector of the economy.
However, deploying deep learning models in production presents unique challenges. The concept of
[technical debt](https://research.google.com/pubs/pub43146/) highlights the significant maintenance costs associated
with running machine learning systems in production. MLOps, inspired by classical DevOps, aims to address these
challenges by developing methods, processes, and tools to streamline the development and deployment of deep learning
models.

While MLOps concepts and tools can be applied to classical machine learning models (e.g., K-nearest neighbor, Random
Forest), deep learning introduces specific challenges related to the size of data and models. Therefore, this course
focuses on deep learning models.

In this module we first refresh the basics of PyTorch and then (optionally) look at how the high-level framework PyTorch
Lightning can remove most of the boilerplate code from our deep learning projects.

## Software Landscape for Deep Learning

Regarding software for Deep Learning, the landscape is currently dominated by three software frameworks (listed in order
of when they were published):

![Logo](figures/deep_learning_software_tensorflow_logo.png){ align=right width="120"}
![Logo](figures/deep_learning_software_pytorch_logo.png){ align=right width="130"}
![Logo](figures/deep_learning_software_jax_logo.png){ align=right width="200"}

* [TensorFlow](https://github.com/tensorflow/tensorflow)

* [PyTorch](https://github.com/pytorch/pytorch)

* [JAX](https://github.com/jax-ml/jax)

A detailed comparison of these frameworks is unnecessary. PyTorch and TensorFlow, being the oldest, have larger
communities and comprehensive feature sets for both research and production. JAX, a newer framework, incorporates
improvements over PyTorch and TensorFlow but is still evolving. Given their different programming paradigms
(object-oriented vs. functional), a direct comparison is not particularly meaningful.

This course uses PyTorch due to its intuitive nature and its prevalence in our research. Currently, PyTorch is the
dominant framework for published models, research papers, and competition winners.

<figure markdown>
![Image](figures/deep_learning_software_pytorch_dominates.png){ width="800" }
<figcaption>
Framework use for generative AI in 2024, from the
<a href="https://www.linuxfoundation.org/hubfs/LF%20Research/lfr_genai24_111924.pdf?hsLang=en"> Linux Foundation
research report</a>.
</figcaption>
</figure>

The intention behind this set of exercises is to get everyone's PyTorch skills up to date. If you're already a
PyTorch-Jedi, feel free to skip the first set of exercises, but I still recommend that you go through them. The
exercises are in large part taken directly from the
[deep learning course at Udacity](https://github.com/udacity/deep-learning-v2-pytorch). Note that these exercises are
given as notebooks, which is the only time we are going to use them actively in the course. Instead, after this set of
exercises, we are going to focus on writing code in Python scripts.

The notebooks contain a lot of explanatory text. The exercises that you are supposed to complete are inlined in the text
in small "exercise" blocks:

<figure markdown>
![Image](figures/deep_learning_software_exercise_format.png){width="1000"}
</figure>

For a refresher on deep learning topics, consult the relevant chapters in the
[deep learning](https://www.deeplearningbook.org/) book by Goodfellow, Bengio, and Courville, which is free to read
online. While expertise in deep learning is not required to pass this course, a basic understanding of the
concepts is beneficial. The course focuses on the software aspects of deploying deep learning models in production.

## A note on installing PyTorch

PyTorch is a huge library with many dependencies. At the time of writing, if you naively install PyTorch like this

```bash
uv add torch
```

in a new virtual environment, this will result in a disk usage of around 5.2 GB (PyTorch 2.15 on Linux)! This is not a
problem if you have to do it one time, but what you will experience throughout this course is that you will end up
downloading and installing your project dependencies over and over again for different reasons (new virtual
environments, containers, continuous integration systems etc.). For this reason, it is worth considering how you install
PyTorch.

When naively installing PyTorch, you will fetch whatever build is available on PyPI which is most likely a GPU-enabled
build. But if you do not have a GPU in your computer, you should instead install the CPU only build. For comparison,
the CPU only build of PyTorch is around 800 MB on disk. I always recommend going to PyTorch's
[homepage](https://pytorch.org/get-started/locally/) and use their selector to get the correct installation command for
your system.

<figure markdown>
![Image](figures/deep_learning_software_install_pytorch.png){ width="800" }
<figcaption>
<a href="https://pytorch.org/get-started/locally/"> Image credit </a>
</figcaption>
</figure>

`uv` has dedicated a [full page](https://docs.astral.sh/uv/guides/integration/pytorch/) to installing PyTorch, which
I recommend you check out. Here is an example of how to configure your `pyproject.toml` file to install only CPU
version of PyTorch using `uv`:

```toml
[project]
name = "project"
version = "0.1.0"
requires-python = ">=3.13"
dependencies = [
    "torch>=2.9.1",
]

[tool.uv.sources]
torch = [
    { index = "pytorch-cpu" },
]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

### ❔ Exercises

<!-- markdownlint-disable -->
[Exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files){ .md-button }
<!-- markdownlint-restore -->

!!! tip "Notebooks and `uv`"

    If you are using `uv` as your package manager, you may need to restart the Jupyter Notebook kernel after installing
    new packages to ensure that the newly installed packages are recognized within the notebook environment.

1. Start a Jupyter Notebook session in your terminal (assuming you are at the root of the course material).
    Alternatively, you should be able to open the notebooks directly in your code editor. For VS Code users you can read
    more about how to work with Jupyter Notebooks
    [in the VS Code documentation](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)

2. Complete the
    [Tensors in PyTorch](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files/1_Tensors_in_PyTorch.ipynb)
    notebook. It focuses on basic manipulation of PyTorch tensors. You can skip this notebook if you are comfortable
    doing this.

3. Complete the
    [Neural Networks in PyTorch](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files/2_Neural_Networks_in_PyTorch.ipynb)
    notebook. It focuses on building a very simple neural network using the PyTorch `nn.Module` interface.

4. Complete the
    [Training Neural Networks](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files/3_Training_Neural_Networks.ipynb)
    notebook. It focuses on how to write a simple training loop for training a neural network.

5. Complete the
    [Fashion MNIST](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files/4_Fashion_MNIST.ipynb)
    notebook, which summarizes concepts learned in notebooks 2 and 3 on building a neural network for classifying the
    [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist) dataset.

6. Complete the
    [Inference and Validation](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files/5_Inference_and_Validation.ipynb)
    notebook. This notebook adds important concepts on how to do inference and validation on our neural network.

7. Complete the
    [Saving_and_Loading_Models](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files/6_Saving_and_Loading_Models.ipynb)
    notebook. This notebook addresses how to save and load model weights. This is important if you want to share a
    model with someone else.

### 🧠 Knowledge check

1. If tensor `a` has shape `[N, d]` and tensor `b` has shape `[M, d]` how can we calculate the pairwise distance
    between rows in `a` and `b` without using a for loop?

    ??? success "Solution"

        We can take advantage of [broadcasting](https://pytorch.org/docs/stable/notes/broadcasting.html) to do this

        ```python
        a = torch.randn(N, d)
        b = torch.randn(M, d)
        dist = torch.sum((a.unsqueeze(1) - b.unsqueeze(0))**2, dim=2)  # shape [N, M]
        ```

2. What should be the size of `S` for an input image of size 1x28x28, and how many parameters does the neural network
    then have?

    ```python
    from torch import nn
    neural_net = nn.Sequential(
        nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.Flatten(), nn.Linear(S, 10)
    )
    ```

    ??? success "Solution"

        Since both convolutions have a kernel size of 3, stride 1 (default value) and no padding that means that we lose
        2 pixels in each dimension, because the kernel cannot be centered on the edge pixels. Therefore, the output
        of the first convolution would be 32x26x26. The output of the second convolution would be 64x24x24. The size of
        `S` must therefore be `64 * 24 * 24 = 36864`. The number of parameters in a convolutional layer is
        `kernel_size * kernel_size * in_channels * out_channels + out_channels` (last term is the bias) and the number
        of parameters in a linear layer is `in_features * out_features + out_features` (last term is the bias).
        Therefore, the total number of parameters in the network is
        `3*3*1*32 + 32 + 3*3*32*64 + 64 + 36864*10 + 10 = 387,466`, which could be calculated by running:

        ```python
        sum(p.numel() for p in neural_net.parameters())
        ```

3. A working training loop in PyTorch should have these three function calls: `optimizer.zero_grad()`,
    `loss.backward()`, `optimizer.step()`. Explain what would happen in the training loop (or implement it) if you
    forgot each of the function calls.

    ??? success "Solution"

        `optimizer.zero_grad()` is in charge of zeroing the gradient. If this is not done, then gradients would
        accumulate over the steps, leading to exploding gradients. `loss.backward()` is in charge of calculating the
        gradients. If this is not done, then the gradients will not be calculated and the optimizer will not be able
        to update the weights. `optimizer.step()` is in charge of updating the weights. If this is not done, then the
        weights will not be updated and the model will not learn anything.

### ❔ Final exercise

As the final exercise, we will develop a simple baseline model that we will continue to develop during the course.
For this exercise, we use the [Rock-Paper-Scissors](https://laurencemoroney.com/datasets.html) dataset by Laurence
Moroney, licensed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). It consists of computer-generated
images of hands showing rock, paper or scissors, and the task is to classify which of the three a hand is showing. We
have chosen it because later in the course you will take photos of your own hands and see how a model trained on
computer-generated hands copes with the real world. The course keeps a copy of the dataset on the
[Hugging Face Hub](https://huggingface.co/datasets/skaftenicki/rock-paper-scissors), which you can download with this
command:

```bash
uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
    --local-dir data/rps --include "images/batch-000/*" --include "labels/batch-000/*" --include "test/*"
```

The download consists of a few thousand small files and can take around 5 minutes. The command places the data in a
subfolder called `data/rps` in the root of the project, laid out as follows:

```txt
data/rps
├── images/batch-000/     # 2,370 training images, e.g. paper01-000.png
├── labels/batch-000/
│   └── labels.csv        # the label of each training image
└── test/                 # 372 test images, one folder per class
    ├── paper/
    ├── rock/
    └── scissors/
```

Your overall task is the following:

> **Implement a Rock-Paper-Scissors neural network that achieves at least 80% accuracy on the test set.**

Before any training can start, you should look at the data. The images are 300x300 pixels, but a small network trained
on 64x64 images is good enough for this task and much faster to train. The test images show other hands than the
training images, so your model needs to generalize. Randomly flipping, rotating and changing the colors of the training
images (called *data augmentation*) helps a lot with this.

One key point of this course is trying to stay organized. Spending time now organizing your code will save time in the
future as you start to add more and more features. As subgoals, please complete the following exercises:

1. Implement your model in a script called `model.py`.

    ??? example "Starting point for `model.py`"

        ```python linenums="1" title="model.py"
        --8<-- "s1_development_environment/exercise_files/final_exercise/model.py"
        ```

    ??? success "Solution"

        The provided solution implements a convolutional neural network with 3 convolutional layers and a single
        fully connected layer. Because the Rock-Paper-Scissors dataset consists of images, we want an architecture that
        can take advantage of the spatial information in the images. Before the fully connected layer, each feature map
        is averaged into a single value (global average pooling), which keeps the number of parameters small.

        ```python linenums="1" title="model.py"
        --8<-- "s1_development_environment/exercise_files/final_exercise/model_solution.py"
        ```

2. Implement your data setup in a script called `data.py`. The images are stored as PNG files, which you can open with
    the `PIL` library that comes with `torchvision`. The labels of the training images are in `labels.csv`, and the
    labels of the test images are given by the folder they are in.

    !!! warning "Saving the model"

        When saving the model, you should use `#!python torch.save(model.state_dict(), "model.pt")`, and when loading
        the model, you should use `#!python model.load_state_dict(torch.load("model.pt"))`. If you do
        `#!python torch.save(model, "model.pt")`, this can lead to problems when loading the model later on, as it will
        try to not only save the model weights but also the model definition. This can lead to problems if you change
        the model definition later (which you are most likely going to do).

    ??? example "Starting point for `data.py`"

        ```python linenums="1" title="data.py"
        --8<-- "s1_development_environment/exercise_files/final_exercise/data.py"
        ```

    ??? success "Solution"

        Each image is loaded with `PIL`, converted to RGB (the PNG files also have a transparency channel), cropped to
        a centre square and resized to 64x64 pixels (highlighted lines). The rotation fix with `exif_transpose` does
        nothing for these images, but photos taken with a phone store their rotation separately from the pixels, which
        becomes important later in the course. Because the dataset is small, we load all images into memory once as a
        single tensor of shape `[N, C, H, W]`, where `N` is the number of samples, `C` is the number of channels, `H` is
        the height of the image and `W` is the width of the image. This is the shape convolutional neural networks
        (which we propose as a solution) expect.

        The custom `Dataset` class applies the data augmentation to each training image when it is requested and scales
        the pixel values from integers in `[0, 255]` to floats in `[0, 1]`. Additionally, we have added functionality in
        the solution for plotting the images together with the labels for inspection. Remember: all good machine
        learning starts with a good understanding of the data.

        ```python linenums="1" hl_lines="22 23" title="data.py"
        --8<-- "s1_development_environment/exercise_files/final_exercise/data_solution.py"
        ```

3. Implement training and evaluation of your model in the `main.py` script. The `main.py` script should be able to take
    additional subcommands indicating if the model is being trained or evaluated. It will look something like this:

    ```bash
    uv run main.py train --lr 1e-4
    uv run main.py evaluate model.pth
    ```

    which can be implemented in various ways. We provide you with a starting script that uses the `typer` library to
    define a command line interface (CLI), which you can learn more about in
    [this module](../s2_organisation_and_version_control/cli.md) later in the course.

    ??? note "VS Code and command line arguments"

        If you try to execute the above code in VS Code using the debugger (F5) or the build run functionality in the
        upper right corner:

        <figure markdown>
        ![Image](figures/deep_learning_software_vscode_run.png){width="300"}
        </figure>

        you will get an error message saying that you need to select a command to run e.g. `main.py` either needs the
        `train` or `evaluate` command. This can be fixed by adding a `launch.json` to a specialized `.vscode` folder in
        the root of the project. The `launch.json` file should look something like this:

        ```json
        {
            "version": "0.2.0",
            "configurations": [
                {
                    "name": "Train",
                    "type": "debugpy",
                    "request": "launch",
                    "program": "${file}",
                    "args": [
                        "train",
                        "--lr",
                        "1e-4"
                    ],
                    "console": "integratedTerminal",
                    "justMyCode": true
                }
            ]
        }
        ```

        This will inform VS Code that when we execute the current file (in this case `main.py`), we want to run it with
        the `train` command and additionally pass the `--lr` argument with the value `1e-4`. You can read more about
        creating a `launch.json` file [here](https://code.visualstudio.com/docs/python/debugging). If you want to have
        multiple configurations you can add them to the `configurations` list as additional dictionaries.

    ??? example "Starting point for `main.py`"

        ```python linenums="1" title="main.py"
        --8<-- "s1_development_environment/exercise_files/final_exercise/main.py"
        ```

    ??? success "Solution"

        The solution implements a simple training loop and evaluation loop. Furthermore, we have added additional
        hyperparameters that can be passed to the training loop. Highlighted in the solution are the different lines
        where we ensure that our model and data are moved to the GPU (or Apple MPS accelerator if you have a newer Mac)
        if available.

        ```python linenums="1" hl_lines="7 18 30 60 69" title="main.py"
        --8<-- "s1_development_environment/exercise_files/final_exercise/main_solution.py"
        ```

4. As documentation that your model is working when running the `train` command, the script needs to produce a single
    plot with the training curve (training step vs. training loss). When the `evaluate` command is run, it should write
    the test set accuracy to the terminal.

It is part of the exercise not to implement this in notebooks, as code development in real life happens in scripts.
As the model is simple to run (for now), you should be able to complete the exercise on your laptop,
even if you are only training on CPU. That said, you are allowed to upload your scripts to your own "Google Drive" and
then you can call your scripts from a Google Colab notebook, which is shown in the image below where all code is
placed in the `fashion_trainer.py` script and the Colab notebook is just used to execute it.

![colab](figures/deep_learning_software_colab.png)

Be sure to have completed the final exercise before the next session, as we will be building on top of the model
you have created.

## PyTorch Lightning

!!! tip "Optional but preferred"

    This part of the module is optional, but we recommend it. Many of the later exercises in the course can be solved
    with less code if your model is written in PyTorch Lightning. If you build your project on another high-level
    framework, for example the Hugging Face libraries, an extra Lightning abstraction makes little sense and you can
    skip this part.

Boilerplate is a general term that describes any *standardized* text, copy, documents, methods, or procedures that may
be used over and over again without making major changes to the original. But how does this relate to doing machine learning
projects? If you have already tried doing a couple of projects within machine learning you will probably have seen a
pattern: every project usually consists of these three aspects of code:

* a model implementation
* some training code
* a collection of utilities for saving models, logging images, etc.

While the latter two certainly seem important, in most cases the actual *development* or *research* often revolves
around defining the model. In this sense, both the training code and the utilities become boilerplate that should just
carry over from one project to another. But the problem is that we usually have not generalized our training code to
take care of the small adjustments that may be required in future projects and we therefore end up implementing it over
and over again every time we start a new project. This is of course a waste of our time that we should try to
find a solution to.

This is where high-level frameworks come into play. High-level frameworks are built on top of another framework
(PyTorch in this case) and try to abstract/standardize how to do particular tasks such as training. At first it may
seem irritating that you need to comply with someone else's code structure, however there is a good reason for that. The
idea is that you can focus on what really matters (your task, model architecture etc.) and do not have to worry about
the actual boilerplate that comes with it.

The most popular high-level (training) frameworks within the `PyTorch` ecosystem are:

* [fast.ai](https://github.com/fastai/fastai)
* [Ignite](https://github.com/pytorch/ignite)
* [skorch](https://github.com/skorch-dev/skorch)
* [PyTorch Lightning](https://github.com/Lightning-AI/lightning)
* [Hugging Face Accelerate](https://github.com/huggingface/accelerate) (a thin layer for device placement and
    distributed training) and the [Hugging Face Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)
    (if you work with `transformers` models)

They all offer many of the same features, so choosing one over the other for most projects should not matter that much.
We are here going to use `PyTorch Lightning`, as it offers all the functionality that we are going to need later in the
course.

!!! tip "Plain PyTorch, Lightning or Hugging Face?"

    In general they can all accomplish the job, but these are general recommendations on when to use what:

    * **Plain PyTorch**: when the training loop itself is what you are working on (custom optimization schemes, unusual
        training procedures) or the project is small enough that a framework adds more than it removes.
    * **PyTorch Lightning**: when you write your own models and want logging, checkpointing, mixed precision and
        multi-GPU training without writing that code yourself. This is the default we recommend for the course project.
    * **Hugging Face libraries** (`transformers`, `diffusers`, `accelerate`): when you fine-tune a pretrained model from
        the Hugging Face Hub. Their `Trainer` already handles the boilerplate, so wrapping it in Lightning adds little.

In general refer to the [documentation](https://lightning.ai/docs/pytorch/stable/) from PyTorch Lightning
if in doubt about how to format your code for doing specific tasks. We are here going to explain the key concepts of
the API that you need to understand to use the framework, starting with the `LightningModule` and the `Trainer`.

### LightningModule

The `LightningModule` is a subclass of a standard `nn.Module` that basically adds additional structure. In addition to
the standard `__init__` and `forward` methods that need to be implemented in a `nn.Module`, a `LightningModule` further
requires two more methods implemented:

* `training_step`: should contain your actual training code e.g. given a batch of data this should return the loss
    that you want to optimize

* `configure_optimizers`: should return the optimizer that you want to use

Below these two methods are shown added to a standard image classifier

<figure markdown>
![Image](figures/deep_learning_software_lightning.png){width="700" }
</figure>

Compared to a standard `nn.Module`, the additional methods in the `LightningModule` basically specify exactly how you
want to optimize your model.

### Trainer

The second component to lightning is the `Trainer` object. As the name suggests, the `Trainer` object takes care of the
actual training, automating everything that you do not want to worry about.

```python
from pytorch_lightning import Trainer
model = MyAwesomeModel()  # this is our LightningModule
trainer = Trainer()
trainer.fit(model)
```

That's essentially all that you need to specify in lightning to have a working model. The trainer object does not
have methods that you need to implement yourself, but it has a bunch of arguments that can be used to control how many
epochs you want to train, if you want to run on gpu, etc. To get the training of our model to work we just need to
specify how our data should be fed into the lightning framework.

### Data

For organizing our code that has to do with data in `Lightning` we essentially have three different options. However,
all three assume that we are using `torch.utils.data.DataLoader` for the data loading.

1. If we already have a `train_dataloader` and possibly also a `val_dataloader` and `test_dataloader` defined we can
    simply add them to our `LightningModule` using the similarly named methods:

    ```python
    def train_dataloader(self):
        return DataLoader(...)

    def val_dataloader(self):
        return DataLoader(...)

    def test_dataloader(self):
        return DataLoader(...)
    ```

2. Maybe even simpler, we can directly feed such dataloaders into the `fit` method of the `Trainer` object:

    ```python
    trainer.fit(model, train_dataloader, val_dataloader)
    trainer.test(model, test_dataloader)
    ```

3. Finally, `Lightning` also has the `LightningDataModule` that organizes data loading into a single structure, see
    this [page](https://lightning.ai/docs/pytorch/stable/data/datamodule.html) for more info. Putting
    data loading into a `DataModule` makes sense as it can then be reused between projects.

### Callbacks

Callbacks are one way to add additional functionality to your model, that strictly speaking is not already part of your
model. Callbacks should therefore be seen as a self-contained feature that can be reused between projects. You have the
option of implementing callbacks yourself (by inheriting from the `pytorch_lightning.callbacks.Callback` base class) or
using one of the
[built-in callbacks](https://lightning.ai/docs/pytorch/stable/extensions/callbacks.html#built-in-callbacks).
Of particular interest are the `ModelCheckpoint` and `EarlyStopping` callbacks:

* The `ModelCheckpoint` makes sure to save checkpoints of your model. This is in principle not hard to do yourself, but
    the `ModelCheckpoint` callback offers additional functionality by saving checkpoints only when some metric improves,
    or only save the best `K` performing models, etc.

    ```python
    model = MyModel()
    checkpoint_callback = ModelCheckpoint(
        dirpath="./models", monitor="val_loss", mode="min"
    )
    trainer = Trainer(callbacks=[checkpoint_callback])
    trainer.fit(model)
    ```

* The `EarlyStopping` callback can help you prevent overfitting by automatically stopping the training if a certain
    value is not improving anymore:

    ```python
    model = MyModel()
    early_stopping_callback = EarlyStopping(
        monitor="val_loss", patience=3, verbose=True, mode="min"
    )
    trainer = Trainer(callbacks=[early_stopping_callback])
    trainer.fit(model)
    ```

Multiple callbacks can be used by passing them all in a list e.g.

```python
trainer = Trainer(callbacks=[checkpoint_callback, early_stopping_callback])
```

### ❔ Exercises

Please note that in the following exercise we will basically ask you to reformat all your Rock-Paper-Scissors code to
follow the lightning standard, such that we can take advantage of all the tricks the framework has to offer. The reason
we did not implement our model in `lightning` to begin with is that to truly understand why it is beneficial to use a
high-level framework to do some of the heavy lifting you need to have gone through some implementation troubles
yourself.

1. Install pytorch lightning:

    ```bash
    uv add pytorch-lightning
    ```

2. Convert your Rock-Paper-Scissors model into a `LightningModule`. You can either choose to completely overwrite your
    old model or implement it in a new file. The bare minimum that you need to add while converting to get it working
    with the rest of lightning:

    * The `training_step` method. This function should contain essentially what goes into a single
        training step and should return the loss at the end

    * The `configure_optimizers` method

    Please read the [documentation](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html)
    for more info.

    ??? success "Solution"

        ```python linenums="1" hl_lines="31-39" title="lightning.py"
        --8<-- "s1_development_environment/exercise_files/lightning_solution.py"
        ```

3. Make sure your data is formatted such that it can be loaded using the `torch.utils.data.DataLoader` object.

4. Instantiate a `Trainer` object. It is recommended to take a look at the
    [trainer arguments](https://lightning.ai/docs/pytorch/stable/common/trainer.html#trainer-flags) (there
    are many of them) and maybe adjust some of them:

    1. Investigate what the `default_root_dir` flag does.

    2. By default lightning will run for 1000 epochs. This may be too much (for now). Change this by
        changing the appropriate flag. Additionally, there is also a flag to set the maximum number of steps that we
        should train for.

        ??? success "Solution"

            Setting the `max_epochs` will accomplish this.

            ```python
            trainer = Trainer(max_epochs=10)
            ```

            Additionally, you may consider instead setting the `max_steps` flag to limit based on the number of steps or
            `max_time` to limit based on time. Similarly, the flags `min_epochs` and `min_steps` can be used to set the
            minimum number of epochs or steps.

    3. To start with we also want to limit the amount of training data to 20% of its original size. Which
        trainer flag do you need to set for this to work?

        ??? success "Solution"

            Setting the `limit_train_batches` flag will accomplish this.

            ```python
            trainer = Trainer(limit_train_batches=0.2)
            ```

            Similarly, you can also set the `limit_val_batches` and `limit_test_batches` flags to limit the validation
            and test data.

5. Try fitting your model: `trainer.fit(model)`

6. Now try adding some `callbacks` to your trainer.

    ??? success "Solution"

        ```python
        early_stopping_callback = EarlyStopping(
            monitor="val_loss", patience=3, verbose=True, mode="min"
        )
        checkpoint_callback = ModelCheckpoint(
            dirpath="./models", monitor="val_loss", mode="min"
        )
        trainer = Trainer(callbacks=[early_stopping_callback, checkpoint_callback])
        ```

7. Finally, we maybe also want to do some validation or testing. In lightning we just need to add the `validation_step`
    and `test_step` to our lightning module and supply the respective data in the form of a separate dataloader. Try to
    at least implement one of them.

    ??? success "Solution"

        Both the validation and test steps can be implemented in the same way as the training step:

        ```python
        def validation_step(self, batch) -> None:
            data, target = batch
            preds = self(data)
            loss = self.criterion(preds, target)
            acc = (target == preds.argmax(dim=-1)).float().mean()
            self.log('val_loss', loss, on_epoch=True)
            self.log('val_acc', acc, on_epoch=True)
        ```

        Two things to note here are that we are setting the `on_epoch` flag to `True` in the `self.log` method.
        This is because we want to log the validation loss and accuracy only once per epoch. Additionally, we are not
        returning anything from the `validation_step` method because we do not optimize over the loss.

8. (Optional, requires GPU) One of the big advantages of using `lightning` is that you do not need to deal with device
    placement, i.e. calling `.to('cuda')` everywhere. If you have a GPU, try to set the `accelerator` and `devices` flags
    in the trainer. If you do not have one, do not worry, we are going to return to this when we run training in the
    cloud.

    ??? success "Solution"

        The two arguments `accelerator` and `devices` can be used to specify which devices to run on and how many to run
        on. For example, to run on a single GPU you can do

        ```python
        trainer = Trainer(accelerator="gpu", devices=1)
        ```

        As an alternative the accelerator can just be set to `#!python accelerator="auto"` to automatically detect the
        best available device.

9. (Optional) By default PyTorch uses `float32` for representing floating point numbers. However, research has shown
    that neural network training is very robust towards a decrease in precision. The great benefit of going from `float32`
    to `float16` is that we get approximately half the
    [memory consumption](https://en.wikipedia.org/wiki/Half-precision_floating-point_format). Try out half-precision
    training in PyTorch lightning. You can enable this by setting the
    [precision](https://lightning.ai/docs/pytorch/stable/common/trainer.html#precision) flag in the `Trainer`.

    ??? success "Solution"

        Lightning supports four different types of reduced precision: two mixed precision variants (16-bit and
        16-bit bfloat, where the model weights remain in full precision) and two true half-precision variants:

        ```python
        # 16-bit mixed precision (model weights remain in torch.float32)
        trainer = Trainer(precision="16-mixed", devices=1)

        # 16-bit bfloat mixed precision (model weights remain in torch.float32)
        trainer = Trainer(precision="bf16-mixed", devices=1)

        # 16-bit precision (model weights get cast to torch.float16)
        trainer = Trainer(precision="16-true", devices=1)

        # 16-bit bfloat precision (model weights get cast to torch.bfloat16)
        trainer = Trainer(precision="bf16-true", devices=1)
        ```

10. (Optional) Another great feature of Lightning is that it allows for easily defining command line interfaces through
    the [Lightning CLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html) feature. The
    Lightning CLI is essentially a drop in replacement for defining command line interfaces (covered later in the
    [module on command line interfaces](../s2_organisation_and_version_control/cli.md)) and can also replace the need
    for config files (covered later in the [module on config files](../s3_reproducibility/config_files.md)) for securing
    reproducibility when working inside the Lightning framework. We highly recommend checking out the feature and that
    you try to refactor your code such that you do not need to call `trainer.fit` anymore but it is instead directly
    controlled from the Lightning CLI.

11. Free exercise: Experiment with what the lightning framework is capable of. Either try out more of the trainer flags,
    some of the other callbacks, or maybe look into some of the other methods that can be implemented in your lightning
    module. Only your imagination is the limit!

That covers the basics of PyTorch Lightning. If you want to deep dive more into the framework, we highly recommend
looking at the different tutorials in the documentation that cover more advanced models and training cases.
Additionally, we want to highlight [Torchmetrics](https://lightning.ai/docs/torchmetrics/stable/) from the Lightning
ecosystem: a collection of machine learning metrics written in PyTorch that also works without Lightning.
