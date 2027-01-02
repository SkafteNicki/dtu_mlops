![Logo](../figures/icons/profiler.png){ align=right width="130"}

# Profilers

---

!!! info "Core Module"

Profiling is about finding out where your program spends its resources. In this module we take a narrow view and only
look at runtime, meaning the time it takes to execute your program. A profiler should at least be able to answer two
questions:

* *"How many times is each function in my code called?"*
* *"How long does each of these functions take?"*

Together, the answers tell you what is worth optimizing. Making a function ten times faster is a waste of your time if
the program only spends 1% of its runtime there.

Today you can ask an AI agent to make your code faster, and it will often do a decent job. It will also happily report a
speedup that is not there. The agent may have timed the code once on a noisy machine, processed less data than before, or
made the model worse in exchange for speed. You can only catch this if you know how to measure yourself. Therefore you
should go through the full process by hand once:

1. **Measure** how long the program takes and how good the result is. This is your *baseline*.
2. **Profile** to find the bottleneck, and work out how much you can gain by removing it.
3. **Change** one thing.
4. **Verify** that the program is faster and still does the same job.

The first two sections go through all four steps using two different profilers. In the last section you get four optimizations
from an agent, and your job is to find out which of them hold up.

## Python profiling

[cProfile](https://docs.python.org/3/library/profile.html) is Python's built-in profiler. It records every function call
in your program, which gives you exact call counts. The price is that recording takes time, so your program runs slower
while being profiled. Use a profiler to find out *where* the time goes, and a normal run without the profiler to find out
*how long* the program takes.

!!! note "Python 3.15 and newer"

    Python 3.15 collected its profilers in a new [profiling](https://docs.python.org/3/library/profiling.html) package.
    `cProfile` still works, but is now an alias for `profiling.tracing`. The package also adds `profiling.sampling`,
    which looks at what the program is doing at regular intervals instead of recording every call. This has close to no
    overhead. The exercises below work on all Python versions used in the course.

### ❔ Exercises

<!-- markdownlint-disable -->
[Exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s4_debugging_and_logging/exercise_files){ .md-button }
<!-- markdownlint-restore -->

1. We are going to optimize the `vae_mnist_working.py` script, which trains a small model on MNIST. Start by running it
    once without a profiler, such that the data gets downloaded. Then run it three more times and write down how long
    each run takes and the average loss in the last epoch. This is your baseline.

    === "Linux/macOS"

        ```bash
        time uv run python vae_mnist_working.py
        ```

    === "Windows (PowerShell)"

        ```powershell
        Measure-Command { uv run python vae_mnist_working.py | Out-Default }
        ```

    ??? example "Script to optimize"

        ```python linenums="1" title="vae_mnist_working.py"
        --8<-- "s4_debugging_and_logging/exercise_files/vae_mnist_working.py"
        ```

2. Before you profile anything: which part of the script do you think takes the most time? Write down your guess.

3. Run `cProfile` on the script and save the result to a file:

    ```bash
    uv run python -m cProfile -o profile.prof vae_mnist_working.py
    ```

    How much slower is the script with the profiler than without?

4. The `profile.prof` file is not human-readable, but the built-in `pstats` module can read it. Print the 15 functions
    with the highest `cumtime` and afterwards the 15 functions with the highest `tottime`:

    ```bash
    uv run python -c "import pstats; pstats.Stats('profile.prof').sort_stats('cumtime').print_stats(15)"
    ```

    What is the difference between `tottime` and `cumtime`? When are they equal?

    ??? success "Solution"

        `tottime` is the time spent in the function itself, excluding the functions it calls. `cumtime` also includes the
        time spent in the functions it calls. They are equal when a function does not call any other functions.

        Sort by `cumtime` to find out which part of your program is slow, and by `tottime` to find the function that does
        the actual work.

5. Look at the `ncalls` column for `__getitem__` in `mnist.py`. Can you explain the number from the size of the dataset
    and the settings in the script? Being able to do this is a quick way to check that a program does the amount of work
    you think it does.

    ??? success "Solution"

        The training set has 60,000 images and we train for 5 epochs, which gives 300,000 calls. The last 100 calls come
        from the single batch of test images that is reconstructed at the end of the script.

6. Tables are hard to get an overview of. Install [snakeviz](https://jiffyclub.github.io/snakeviz/) and use it to
    visualize the profile:

    ```bash
    uv add --dev snakeviz
    uv run snakeviz profile.prof
    ```

    Each bar is a function, its width is the `cumtime` and the bars below it are the functions it calls. What is the
    bottleneck? Did you guess correctly?

    <figure markdown>
    ![Image](figures/profiling_snakeviz.png){ width="700" }
    <figcaption>The data loading part of the script. Your timings will be different.</figcaption>
    </figure>

    !!! tip "Snakeviz does not always start at your script"

        On some Python versions, snakeviz uses the slowest function as the top bar instead of your script, as in the
        image above. The full width is then not the full runtime. The total is printed at the top of the output from
        `pstats`, and you can click on a function in the table below the figure to show that function instead.

    ??? success "Solution"

        The bottleneck is not the neural network but loading the data, `__next__` in `dataloader.py`. Following the bars
        down, most of the time is spent in `__getitem__` in `mnist.py`, which creates a PIL image, and in `to_tensor`,
        which converts that image back to a tensor.

7. Before fixing the bottleneck, work out how much you can gain. If a part takes up a fraction `p` of the runtime, then
    removing it completely gives you

    ```text
    maximum speedup = 1 / (1 - p)
    ```

    This is a special case of [Amdahl's law](https://en.wikipedia.org/wiki/Amdahl%27s_law). Calculate the
    maximum speedup from removing all data loading. What would you say to an agent that claims to have made this script
    10 times faster by only changing the data loading?

    ??? success "Solution"

        On our laptop, data loading took 21.9 of 39.3 seconds, so `p = 0.56` and the maximum speedup is
        `1 / (1 - 0.56) = 2.3`. A speedup of 10 from data loading alone is impossible, so either
        something else changed or the measurement is wrong.

        This is only an estimate. `cProfile` adds time to every Python function call, and the data loading consists of
        millions of small calls. It therefore looks slower than it is, so the real maximum is likely lower.

8. Fix the bottleneck. Hint: what is the type of `train_dataset.data`, and what does the script do to it every time an
    image is loaded?

    ??? success "Solution"

        The images are already stored as a tensor, but `MNIST`
        [converts each of them to a PIL image](https://github.com/pytorch/vision/blob/d3beb52a00e16c71e821e192bcc592d614a490c0/torchvision/datasets/mnist.py#L141-L143)
        to be consistent with other datasets, and the `ToTensor` transform then converts it back. We can skip both by
        converting the full dataset once and storing it in a `TensorDataset`:

        ```python
        from torch.utils.data import TensorDataset

        train_dataset = MNIST(dataset_path, train=True, download=True)
        train_dataset = TensorDataset(train_dataset.data.float() / 255.0, train_dataset.targets)
        test_dataset = MNIST(dataset_path, train=False, download=True)
        test_dataset = TensorDataset(test_dataset.data.float() / 255.0, test_dataset.targets)
        ```

        `ToTensor` also scales the images to the [0, 1] range, which is why we need to divide by 255.

9. Verify the fix. Run the new script three times without the profiler and compare the times and loss to your baseline.
    Is the speedup below the maximum you calculated? Then profile it again. What is the bottleneck now?

    If the times vary a lot between runs, add `torch.set_num_threads(4)` after the imports in both versions and measure
    both again. By default, PyTorch uses many CPU threads, and for a model this small they can spend more time waiting for
    each other than computing.

    ??? success "Solution"

        The loss should be about the same as before. These are the training times for 2 epochs on our laptop, measured
        three times without a GPU:

        | Threads | Before | After |
        | --- | --- | --- |
        | 14 (default) | 8.2 s, 9.9 s, 13.8 s | 5.1 s, 7.8 s, 7.9 s |
        | 6 | 6.4 s, 6.7 s, 8.3 s | 3.3 s, 3.4 s, 3.6 s |

        With the default setting, a single run of each version could have shown anything from almost no speedup to 2.7
        times faster. With fewer threads the picture is clear: the fix makes training about 2 times faster. Limiting the
        number of threads was also an optimization in itself, which the profile did not directly tell us about.

        The bottleneck is now spread over the optimizer, the forward and backward pass, and what is left of the data
        loading.

## PyTorch profiling

`cProfile` only sees Python functions. In PyTorch most of the work happens in C++ or on a GPU, and the CPU does not wait
for the GPU to finish. To see what is going on there, we need the
[built-in profiler in PyTorch](https://docs.pytorch.org/docs/stable/profiler.html). It records the individual operations,
such as `aten::addmm` (a matrix multiplication), on both the CPU and GPU. You use it by wrapping the code that you want
to profile:

```python
from torch.profiler import ProfilerActivity, profile

with profile(activities=[ProfilerActivity.CPU]) as prof:
    output = model(data)
```

!!! warning "TensorBoard plugin"

    Many guides show the results in TensorBoard using the `torch-tb-profiler` plugin. The plugin is no longer
    maintained, so we use the [Perfetto](https://ui.perfetto.dev/) trace viewer instead.

### ❔ Exercises

1. Start with a simple example that profiles the forward pass of a ResNet-18 model:

    ```python
    import torch
    from torch.profiler import ProfilerActivity, profile
    from torchvision.models import resnet18

    model = resnet18()
    inputs = torch.randn(5, 3, 224, 224)

    with profile(activities=[ProfilerActivity.CPU], record_shapes=True, profile_memory=True) as prof:
        model(inputs)

    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
    ```

    1. Which operation uses the most CPU time? What is the difference between `Self CPU` and `CPU total`, and what do
        they correspond to in `cProfile`?

        ??? success "Solution"

            The convolutions take up most of the time. `Self CPU` corresponds to `tottime` and `CPU total` to `cumtime`.
            This is why `aten::conv2d` has a high `CPU total` but a low `Self CPU`: it only calls other operations that
            do the work.

    2. Group the operations by the shape of their input using `prof.key_averages(group_by_input_shape=True)`. Is there a
        connection between the shape and the cost of an operation?

    3. Sort the table by `self_cpu_memory_usage`. Which operations allocate the most memory?

2. A single forward pass is a bad sample. The first pass is often slower than the rest, because memory has to be allocated
    and caches are empty. Try timing 10 forward passes individually, using `time.perf_counter()`, to see if this is the
    case on your machine. When profiling we therefore want to skip the first steps, which is what the `schedule` argument
    is for:

    ```python
    from torch.profiler import schedule

    with profile(
        activities=[ProfilerActivity.CPU],
        schedule=schedule(wait=5, warmup=5, active=10, repeat=1),
    ) as prof:
        for _ in range(20):
            model(inputs)
            prof.step()  # tell the profiler that a step is done
    ```

    What do the arguments `wait`, `warmup` and `active` do?

    ??? success "Solution"

        The profiler does nothing for the first `wait` steps. In the next `warmup` steps it is running, but the results
        are thrown away because starting the profiler has its own overhead. The next `active` steps are recorded.

3. Use the PyTorch profiler on the training loop in the *original* `vae_mnist_working.py` script.

    1. Profile 10 training steps using a schedule as above. If you have an Nvidia GPU, add `ProfilerActivity.CUDA` to the
        activities. Use `torch.profiler.record_function` to give the parts of the training step a name:

        ```python
        from torch.profiler import record_function

        with record_function("forward"):
            x_hat, mean, log_var = model(x)
        ```

        The profiler cannot record the GPU in a Mac. If you have one, set `DEVICE = torch.device("cpu")` in the script
        such that all the work shows up in the profile.

        Print the table. Does the PyTorch profiler agree with `cProfile` on the bottleneck?

        ??? success "Solution"

            ```python linenums="1" title="vae_mnist_pytorch_profiler_solution.py"
            --8<-- "s4_debugging_and_logging/exercise_files/vae_mnist_pytorch_profiler_solution.py"
            ```

            They agree: the data loader, called `enumerate(DataLoader)#...`, is the most expensive part of the step.

    2. Export the trace after the `with` block and open it in [Perfetto](https://ui.perfetto.dev/) by dragging the file
        into the browser window. The file is not uploaded, everything happens in your browser.

        ```python
        prof.export_chrome_trace("trace.json")
        ```

        Note that a trace can only be exported once per profiling run. Otherwise you get the error
        `Trace is already saved`.

        Time runs from left to right, and operations are shown below the operation that called them. Use `W` and `S` to
        zoom and `A` and `D` to move. Find a single training step (`ProfilerStep#`) and identify the data loading,
        forward, backward and optimizer parts.

        <figure markdown>
        ![Image](figures/profiling_perfetto_before.png){ width="900" }
        <figcaption>
        Training steps on a laptop with a GPU. `python 0` is the GPU, the rows above it are the CPU.
        </figcaption>
        </figure>

    3. Look at the GPU row at the bottom of the image above, where yellow means that it is working.
        What is the GPU doing most of the time? Would a faster GPU help?

        ??? success "Solution"

            The GPU is idle most of the time, because it waits for the CPU to load the next batch. In the 10 recorded
            steps, the GPU worked for about 5 ms out of 75 ms. A faster GPU would make almost no difference, but you
            would pay more for it in the cloud.

    4. Apply your fix from the first set of exercises and create a new trace. What has changed?

        ??? success "Solution"

            <figure markdown>
            ![Image](figures/profiling_perfetto_after.png){ width="900" }
            </figure>

            Pay attention to the time axis. The training steps are less than half as long, because the data loading part
            has shrunk while the rest is about the same. The GPU still has gaps because the model is tiny.

4. (Optional, requires an Nvidia GPU) Operations on the GPU are *asynchronous*: PyTorch adds them to a queue and continues
    with the next line of code. Run the following code. Which of the two timings is right?

    ```python
    import time

    import torch

    x = torch.randn(8000, 8000, device="cuda")
    torch.cuda.synchronize()

    start = time.perf_counter()
    y = x @ x
    print(f"Without synchronize: {time.perf_counter() - start:.4f} s")
    torch.cuda.synchronize()
    print(f"With synchronize:    {time.perf_counter() - start:.4f} s")
    ```

    ??? success "Solution"

        The one with `synchronize`, which waits until the GPU is done. The first only measures how long it takes to add
        the operation to the queue. On our laptop that is 0.0001 seconds, while the matrix multiplication takes 0.16
        seconds. Forgetting this is one of the easiest ways to report a speedup of 1000x. On Apple silicon the
        corresponding function is `torch.mps.synchronize()`.

## Verifying a speedup

You have now optimized a program yourself. Next, imagine that you asked an agent to do it. It comes back with four
changes and a benchmark. Before accepting a claim like this, ask the following questions:

* **Is it the same work?** Compare the number of samples and training steps.
* **Is the result as good?** Compare the loss or accuracy, not only the time.
* **Is the comparison fair?** Use the same machine, do a warm-up run first and synchronize the GPU.
* **Is it larger than the noise?** Repeat the measurement and look at the spread.
* **Is it possible?** Compare the speedup to the maximum from Amdahl's law.

### ❔ Exercises

The agent was asked to *"make the training script faster without changing what it does"*. Its changes are in
`agent_optimizations.py`, where each change is a function that trains a model from scratch and returns it.

??? example "The agent's changes"

    ```python linenums="1" title="agent_optimizations.py"
    --8<-- "s4_debugging_and_logging/exercise_files/agent_optimizations.py"
    ```

1. Run the script to get the agent's benchmark. Which change looks the best?

    ```bash
    uv run python agent_optimizations.py
    ```

2. Do not look for errors in the changes yet, but look at the function `agent_benchmark`. What is wrong with the way the
    agent measures the speedup?

    ??? success "Solution"

        * Every function only runs once, so we do not know how much the time varies between runs.
        * The baseline always runs first, so it alone pays for the warm-up. This makes all changes look better.
        * It does not synchronize the GPU.
        * It never looks at the trained models, so it cannot see if they got worse.

3. Write your own benchmark in a new file that imports the functions from `agent_optimizations.py`. It should do a warm-up
    run, repeat each measurement at least 5 times and report the median, minimum and maximum time. It should also report
    the mean and standard deviation of the test accuracy.

    !!! tip "Your laptop changes speed"

        Laptops get slower when they get hot or run on battery. Plug in the charger, close other programs and alternate
        between the functions (baseline, A, B, C, D, baseline, A, ...) instead of running the same one 5 times in a row.
        Do not run other benchmarks at the same time.

    ??? success "Solution"

        ```python linenums="1" title="verify_speedup_solution.py"
        --8<-- "s4_debugging_and_logging/exercise_files/verify_speedup_solution.py"
        ```

4. Check that each change does the same amount of work as the baseline by counting the number of optimizer steps. You can
    do this with `cProfile`, by looking at `ncalls`, or by adding a counter to your benchmark.

5. Now decide for each of the four changes: would you accept it, reject it or ask for a correction? Use your measurements
    to argue for it, and then find the explanation in the code.

    ??? success "Solution"

        This is what we got on a laptop CPU. Your times will be different, but the conclusions should be the same:

        ```text
        variant      median      min      max  speedup  steps          accuracy
        baseline      2.21s    2.12s    2.64s     1.0x    600     0.947 ± 0.002
        A             0.80s    0.78s    0.84s     2.7x    600     0.947 ± 0.002
        B             0.10s    0.09s    0.11s    21.7x    100     0.910 ± 0.004
        C             0.54s    0.53s    0.58s     4.1x     30     0.874 ± 0.002
        D             2.23s    2.19s    2.58s     1.0x    600     0.947 ± 0.002
        ```

        * **A: accept.** The same number of steps, the same accuracy, and the slowest run is much faster than the fastest
            run of the baseline. This is the same fix that you made earlier.
        * **B: ask for a correction.** It only takes 100 steps, because it loads the test set (`train=False`) with 10,000
            images instead of the training set with 60,000. This is worse than just doing less work: the model is now
            trained on the data we evaluate it on, so its accuracy cannot be trusted either.
        * **C: reject.** It sees the same number of images, but a batch size of 2000 means only 30 optimizer steps and the
            accuracy drops from 0.947 to 0.874. Larger batches can be a good idea, but then the learning rate or number
            of epochs has to change as well, and the fair comparison is the time it takes to reach the same accuracy.
        * **D: reject.** The difference is smaller than the variation between runs. `set_to_none=True` has been the
            default since PyTorch 2.0, so the code does exactly the same as before.

6. Correct change B such that it does the same work as the baseline, and measure it again. Was the idea any good?

    ??? success "Solution"

        After changing to `load_tensors(train=True)` it takes 600 steps, reaches the same accuracy as the baseline and is
        around 3.5 times faster on our laptop. So the idea was good and even beats change A, but most of the claimed
        speedup was not real.

7. (Optional) Ask a [coding agent](../s1_development_environment/coding_agent.md) to make the training loop in your own
    project faster. Measure the baseline before you start. Afterwards, check its claims with your own benchmark, and not
    one that the agent wrote. Did you end up with the speedup it reported?

## 🧠 Knowledge check

1. Why should you not use the runtime reported by `cProfile` to calculate a speedup?

    ??? success "Solution"

        `cProfile` adds overhead to every Python function call, but not to the work inside C++ code. Code with many small
        Python calls therefore looks slower than it is, and removing those calls looks like a larger gain than it is.

2. Data loading takes up 30% of your training time. An agent reports that training is 2 times faster after it set
    `num_workers=8` in the data loader. Do you believe it?

    ??? success "Solution"

        No. Removing data loading completely gives at most a speedup of `1 / (1 - 0.3) = 1.43`. Something else must have
        changed, the measurement is wrong, or data loading took up more than 30% to begin with.

3. Your script takes 10.2, 9.1 and 11.0 seconds in three runs. After a change it takes 9.5 seconds in a single run. Is the
    change an improvement?

    ??? success "Solution"

        You cannot tell. 9.5 seconds is within the range that you got without the change. You need to repeat the
        measurement for the new version, and probably do more than three runs of both.

4. An agent made your training 3 times faster, and the loss after the last epoch is the same as before. What else would
    you check?

    ??? success "Solution"

        At least that the same data is used for training and evaluation, that the evaluation itself has not changed, and
        that the result holds over multiple runs. Reading the diff is the easiest way to start.

This ends the module on profiling. If you want to go further, there are a few more tools that are worth knowing:

* [line_profiler](https://github.com/pyutils/line_profiler) measures the time of each line in a function. This is useful
    when `cProfile` has found a slow function, but you cannot see which line is causing it.
* [py-spy](https://github.com/benfred/py-spy) is a sampling profiler that can attach to a program that is already
    running, for example a training job that is slower than expected.

If data loading is still your bottleneck, the module on
[distributed data loading](../s9_scalable_applications/data_loading.md) shows how to load data in parallel.
