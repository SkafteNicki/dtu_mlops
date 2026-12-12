
![Logo](../figures/icons/pytorch.png){ align=right width="130"}

# Distributed Data Loading

---

!!! info "Core Module"

One way that deep learning fundamentally changed the way we think about data in machine learning is that *more data is
always better*. This was very much not the case with more traditional machine learning algorithms (random forest,
support vector machines, etc.) where a plateau in performance was often reached for a certain amount of data and did not
improve if more was added. However, as deep learning models have become deeper and deeper, more and more data-hungry,
performance seems to be ever-increasing or at least not reaching a plateau in the same way as for
traditional machine learning.

<figure markdown>
![Image](../figures/ml_data.png){ width="500" }
<figcaption>
<a href="https://www.codesofinterest.com/2017/04/how-deep-should-deep-learning-be.html"> Image credit </a>
</figcaption>
</figure>

As we are trying to feed more and more data into our models, the obvious first question to ask is how to do this
efficiently. As a general rule of thumb, we want the performance bottleneck to be the forward/backward, e.g. the
actual computation in our neural network and not the data loading. By bottleneck, we here refer to the part of our
pipeline that is restricting how fast we can process data. If data loading is our bottleneck, then our compute device
can sit idle while waiting for data to arrive, which is both inefficient and costly. For example, if you are using a
cloud provider for training deep learning models, you are paying by the hour per device, and thus not using them fully
can be costly in the long run.

In the first set of exercises, we are therefore going to focus on distributed data loading, i.e., how to load data in
parallel to make sure that we always have data ready for our compute devices. We are in the following going to look
at what is going on behind the scenes when we use PyTorch to parallelize data loading.

## A closer look at Data loading

Before we talk distributed applications it is important to understand the physical layout of a standard CPU (the
brain of your computer).

<figure markdown>
![Image](../figures/cpu_layout.PNG){ width="500" }
</figure>

Most modern CPUs are a single chip that consists of multiple *cores*. Each core can further be divided into *threads*.
In most laptops, the core count is 4 and there are commonly 2 threads per core. This means that the common laptop has
8 threads. The number of threads a compute unit has is important because that directly corresponds to the number of
parallel operations that can be executed, i.e., one per thread. In a Python terminal you should be able to get the
number of threads in your machine by writing (try it):

```python
import multiprocessing
threads = multiprocessing.cpu_count()  # returns the number of logical cores, i.e. threads
print(f"Number of threads: {threads}")
```

A distributed application is in general any kind of application that parallelizes some or all of its workload.
In these exercises we focus only on distributed data loading, which happens primarily only on the CPU. In `PyTorch` it
is easy to parallelize data loading if you are using their dataset/data loader interface:

```python
from torch.utils.data import Dataset, DataLoader
class MyDataset(Dataset):
    def __init__(self):
        # whatever logic is needed to init the data set
        self.data = ...

    def __getitem__(self, idx):
        # return one item
        return self.data[idx]

dataset = MyDataset()
dataloader = DataLoader(
    dataset,
    batch_size=8,
    num_workers=4  # this is the number of worker processes we want to parallelize the workload over
)
```

Let's take a deep dive into what happens when we iterate over our dataloader, e.g. `next(iter(dataloader))`. First,
we must understand that the process running our script plays the role of the *main* process, and when we set
`num_workers=4` PyTorch starts 4 additional *worker* processes (1). Each worker gets its own copy of the dataset object,
so each of them can call the `__getitem__` method. The operating system then schedules the main process and the workers
on the available threads of the CPU.
{ .annotate }

1. :man_raising_hand: The workers are separate processes and not threads within the same process. Python threads cannot
    run Python code in parallel because of the
    [global interpreter lock (GIL)](https://docs.python.org/3/glossary.html#term-global-interpreter-lock), whereas
    processes can. The price is that processes do not share memory, so everything the workers produce has to be sent
    back to the main process.

<figure markdown>
![Image](../figures/cpu_data_loading1.PNG){ width="500" }
</figure>

Then comes the actual part where we request data. Assume that we have a batch size of 8 and we do not do any shuffling.
The main process does *not* split a single batch between the workers. Instead, each worker is responsible for complete
batches, handed out in a round-robin fashion: worker 0 gets the indices `[0, 1, ..., 7]` of the first batch, worker 1
gets `[8, 9, ..., 15]` of the second batch, and so on. Each worker calls `__getitem__` for every index in its batch,
collates the results into a single tensor and sends the finished batch back to the main process. To keep the compute
device busy, every worker loads `prefetch_factor` batches ahead of time (2 by default), so with 4 workers up to 8
batches can be in flight while the model trains on the current one.

You can confirm this yourself by calling `torch.utils.data.get_worker_info().id` inside `__getitem__` and returning it
together with the data: all samples in a batch come from the same worker, and consecutive batches come from different
workers.

Sending a batch from a worker to the main process is not a free operation. If the processing time of `__getitem__` is
very low (the data is stored in memory, and we just need to index to get it), then it does not make sense to use
multiprocessing: the time saved by loading in parallel is smaller than the cost of starting the workers and moving the
data between processes. Multiprocessing makes sense when the processing time of `__getitem__` is high, for example when
the data is stored as individual files on disk that need to be decoded and augmented.

It is this trade-off that we are going to investigate in the exercises.

### ❔ Exercises

This exercise is intended to be done on the
[labeled faces in the wild (LFW)](https://web.archive.org/web/20250105180242/http://vis-www.cs.umass.edu/lfw/)
dataset. The dataset consists of images of famous people extracted from the internet. The dataset has been used to drive
the field of facial verification, which you can read more about
[in this deep face recognition guide](https://viso.ai/deep-learning/deep-face-recognition/). We are going to imagine
that this dataset cannot fit in memory, and your job is therefore to construct a data pipeline that can be parallelized
based on loading the raw data files (.jpg) at runtime.

1. Download the dataset and extract it to a folder. It does not matter if you choose the non-aligned or aligned version
    of the dataset.

2. We provide the `lfw_dataset.py` file where we have started the process of defining a data class. Fill out
    `__init__`, `__len__` and `__getitem__`. Note that `__getitem__` expects that you return a single `img` which should
    be a `torch.Tensor`. Loading should be done using [PIL Image](https://pillow.readthedocs.io/en/stable/), as `PIL`
    images are the default input format for [torchvision](https://pytorch.org/vision/stable/transforms.html) for
    transforms (for data augmentation).

3. Make sure that the script runs without any additional arguments.

    ```bash
    python lfw_dataset.py
    ```

4. Visualize a single batch by filling out the codeblock after the first *TODO* right after defining the dataloader.
    The visualization should show when launching the script as

    ```bash
    python lfw_dataset.py -visualize_batch
    ```

    Hint: this [tutorial](https://pytorch.org/vision/stable/auto_examples/others/plot_visualization_utils.html).

5. Explore how the number of workers influences the performance. We have already provided code that will pass over 100
    batches from the dataset 5 times and calculate how long it took, which you can play around with by calling

    ```bash
    python lfw_dataset.py -get_timing -num_workers 1
    ```

    Make an [errorbar plot](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.errorbar.html) with the number of
    workers along the x-axis and the timing along the y-axis. The errorbars should correspond to the standard deviation
    over the 5 runs. HINT: if it is taking too long to evaluate, measure the time over fewer batches (set the
    `-batches_to_check` flag). Also if you are not seeing any improvement, try increasing the batch size (since data
    loading is parallelized per batch).

    For certain machines like the Mac with M1 chipset it is necessary to set the `multiprocessing_context` flag in the
    dataloader to `"fork"`. This essentially tells the dataloader how the worker nodes should be created.

6. Retry the experiment where you change the data augmentation to be more complex:

    ```python
    lfw_trans = transforms.Compose([
        transforms.RandomAffine(5, (0.1, 0.1), (0.5, 2.0)),
        # add more transforms here
        transforms.ToTensor()
    ])
    ```

    By making the augmentation more computationally demanding, it should be easier to get a boost in performance when
    using multiple workers because the data augmentation is also executed in parallel.

7. (Optional, requires access to GPU) When training on a GPU it is beneficial to set the `pin_memory` flag to `True`.
    By setting this flag we are telling PyTorch to copy the loaded batches into page-locked (pinned) memory, which makes
    the transfer between the *host* (CPU) and the *device* (GPU) faster and allows it to happen asynchronously with
    `tensor.to(device, non_blocking=True)`.

## 🧠 Knowledge check

1. You set `num_workers=4` and `batch_size=32`. How many samples does each worker load for a single batch, and why?

    ??? success "Solution"

        One worker loads all 32 samples of a batch, and the other workers are busy loading the following batches.
        PyTorch hands out complete batches to the workers in a round-robin fashion; it does not split a batch between
        them.

2. Your dataset loads everything into a tensor in `__init__`, and `__getitem__` is just `return self.data[idx]`. Going
    from `num_workers=0` to `num_workers=8` makes an epoch *slower*. Why?

    ??? success "Solution"

        Indexing an in-memory tensor takes almost no time, so there is nothing to parallelize. What remains is the
        overhead of starting 8 processes and sending every batch from a worker process back to the main process.
        Workers pay off when `__getitem__` does real work, such as reading and decoding files or heavy augmentation.

3. Why does PyTorch use processes and not threads for its workers?

    ??? success "Solution"

        Because of Python's global interpreter lock (GIL), only one thread can run Python code at a time, so threads
        would not speed up a `__getitem__` written in Python. Processes each have their own interpreter and can run in
        parallel, at the cost of not sharing memory with the main process.

4. How would you find out whether data loading is the bottleneck of your training loop?

    ??? success "Solution"

        Measure it. Time how long the loop takes to fetch a batch compared with how long the forward/backward pass
        takes, for example with the PyTorch profiler, or watch GPU utilization with `nvidia-smi`: if the GPU often sits
        at low utilization while the CPU is busy, the GPU is waiting for data.

This ends the module on distributed data loading in PyTorch. If you want to go into more details we highly recommend
that you read [this paper](https://arxiv.org/pdf/2211.04908.pdf) that goes into great detail on analyzing how data
loading in PyTorch works and performance benchmarks.
