![Logo](../figures/icons/onnx.png){ align=right width="130"}
![Logo](../figures/icons/ray.png){ align=right width="130"}

# Deployment of Machine Learning Models

---

!!! info "Optional Module"

In one of the [previous modules](../s7_deployment/apis.md) you learned about how to use
[FastAPI](https://fastapi.tiangolo.com/) to create an API to interact with your machine learning models. FastAPI is a
great framework, but it is a general framework meaning that it was not developed with machine learning applications in
mind. This means that there are features which you may consider to be missing when considering running large scale
machine learning models:

* Dynamic-batching: if you have a large number of requests coming in, you may want to process them in batches to
    reduce the overhead of loading the model and running the inference. This is especially true if you are running your
    model on a GPU, where the overhead of loading the model is significant.

* Async inference: FastAPI does support async requests but not a way to call the model asynchronously. This means that
    if you have a large number of requests coming in, you will have to wait for the model to finish processing (because
    the model is not async) before you can start processing the next request.

* Native GPU support: you can definitely run part of your application in FastAPI if you want to. But again it was not
    built with machine learning in mind, so you will have to do some extra work to get it to work.

It should come as no surprise that multiple frameworks have therefore sprung up that better support deployment of
machine learning algorithms (just listing a few here):

```python exec="1"
# this code is being executed at build time to get the latest number of stars and the date of the last push
import requests

def get_github_info(owner_repo):
    url = f"https://api.github.com/repos/{owner_repo}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        return data.get("stargazers_count", 0), data.get("pushed_at", "")[:10]
    else:
        return None, "N/A"

table =  "| 🌟 Framework | 🧩 Backend Agnostic | 🧠 Model Agnostic | 📂 Repository | ⭐ GitHub Stars | 🕒 Last Push |\n"
table += "|--------------|---------------------|-------------------|---------------|----------------|--------------|\n"

data = [
    ("Ray Serve", "Yes", "Yes", "ray-project/ray"),
    ("BentoML", "Yes", "Yes", "bentoml/bentoml"),
    ("Triton Inference Server", "Yes", "Yes", "triton-inference-server/server"),
    ("OpenVINO Model Server", "Yes", "Yes", "openvinotoolkit/model_server"),
    ("Seldon-core", "Yes", "Yes", "seldonio/seldon-core"),
    ("Litserve", "Yes", "Yes", "Lightning-AI/LitServe"),
    ("Torchserve", "No", "Yes", "pytorch/serve"),
    ("TensorFlow serve", "No", "Yes", "tensorflow/serving"),
    ("vLLM", "No", "No", "vllm-project/vllm")
]

for framework, backend_agnostic, model_agnostic, repo in data:
    stars_count, last_push = get_github_info(repo)
    stars = f"{stars_count / 1000:.1f}k" if stars_count is not None else "⭐ N/A"
    backend = "✅" if backend_agnostic == "Yes" else "❌"
    model = "✅" if model_agnostic == "Yes" else "❌"
    table += f"| {framework} | {backend} | {model} | [🔗 Link](https://github.com/{repo}) | {stars} | {last_push} |\n"

print(table)
```

The first 6 frameworks are backend agnostic, meaning that they are intended to work with whatever computational backend
your model is implemented in (TensorFlow, PyTorch, Jax, Sklearn, etc.), whereas the last 3 are backend specific (PyTorch,
TensorFlow and a custom framework). The first 8 frameworks are model agnostic, meaning that they are intended to work
with whatever model you have implemented, whereas the last one is model specific in this case to LLM's. When choosing a
framework to deploy your model, you should consider the following:

* **Ease of use**. Some frameworks are easier to use and get started with than others, but may have fewer features. As
    an example from the list above, `Litserve` is very easy to get started with but is a relatively new framework and
    may not have all the features you need.

* **Performance**. Some frameworks are optimized for performance, but may be harder to use. As an example from the list
    above, `vLLM` is a very high performance framework for serving large language models but it cannot be used for other
    types of models.

* **Community**. Some frameworks have a large community, which can be helpful if you run into problems. As an example
    from the list above, `Triton Inference Server` was developed by Nvidia and has a large community of users. As a good
    rule of thumb, the more stars a repository has on GitHub, the larger the community. It is also worth checking how
    actively maintained a framework is, since a stopped framework will not get bug fixes or new features. As an example,
    the `Torchserve` repository has been archived and is no longer maintained, and the `Seldon-core` repository has
    not been updated since March 2026.

* **Ownership and license**. A framework is only as stable as the company or community behind it, and the owner,
    the license and even the documentation of a framework can change over time. As an example from the list above,
    `BentoML` was acquired by Modular in February 2026, which was then acquired by Qualcomm in July 2026, and the
    `BentoML` documentation has been offline since November 2026. Similarly, `Seldon-core` changed its license in 2024
    to the Business Source License, which restricts free use in production. It is therefore worth checking who owns a
    framework and under which license it is released before adopting it.

In this module we are going to be looking at the `Ray Serve` framework. It strikes a good balance between ease of use
and having the features that matter when serving models under real load: batching incoming requests, running multiple
replicas of a model, scaling the number of replicas up and down with the traffic, and combining multiple models into one
application. It is also actively maintained, which, as mentioned above, is worth checking before adopting any framework.
However, before we dive into this serving framework, we are going to look at a general way to package our machine
learning models that should work with most of the above frameworks.

## Model Packaging

Whenever we want to serve a machine learning model, we in general need three things:

* The computational graph of the model, e.g. how to pass data through the model to get a prediction
* The weights of the model, e.g. the parameters that the model has learned during training
* A computational backend that can run the model

In the past module on [Docker](../s3_reproducibility/docker.md) we learned how to package all of these things into
a container. This is a great way to package a model, but it is not the only way. The core assumption we have currently
made is that the computational backend is the same as the one we trained the model on. However, this does not need to
be the case. As long as we can export our model and weights to a common format, we can run the model on any backend
that supports this format.

This is exactly what the [Open Neural Network Exchange (ONNX)](https://onnx.ai/) is designed to do. ONNX is a
standardized format for creating and sharing machine learning models. It defines an extensible computation graph model,
as well as definitions of built-in operators and standard data types. The idea behind ONNX is that a model trained with
a specific framework on a specific device, let's say PyTorch on your local computer, can be exported and run with an
entirely different framework and hardware easily. Learning how to export your models to ONNX is therefore a great way
to increase the longevity of your models and not be locked into a specific framework for serving your models.

<figure markdown>
![Image](figures/ml_deployment_onnx.png){ width="1000" }
<figcaption>
The ONNX format is designed to bridge the gap between development and deployment of machine learning models by making
it easy to export models between different frameworks and hardware. For example, PyTorch is in general considered to be
a developer-friendly framework, though it has historically been slow to run inference with.
<a href="https://medium.com/trueface-ai/two-benefits-of-the-onnx-library-for-ml-models-4b3e417df52e"> Image credit </a>
</figcaption>
</figure>

## ❔ Exercises

1. Start by installing ONNX, ONNX Runtime and ONNX Script. This can be done by running the following command:

    ```bash
    uv add onnx onnxruntime onnxscript
    ```

    The first package contains the core ONNX framework, the second package contains the runtime for running ONNX models
    and the third package is a relatively new package that is designed to make it easier to export models to ONNX.

2. Let's start out by converting a model to ONNX. The following code snippets show how to export a PyTorch model to
    ONNX.

    === "PyTorch >= 2.6"

        ```python
        import torch
        import torchvision

        model = torchvision.models.resnet18(weights=None)
        model.eval()

        dummy_input = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            model,
            (dummy_input,),
            "resnet18.onnx",
            input_names=["input"],
            output_names=["output"],
            dynamic_shapes=({0: "batch_size"},),
            dynamo=True,
        )
        ```

    === "PyTorch < 2.6 or Windows"

        ```python
        import torch
        import torchvision

        model = torchvision.models.resnet18(weights=None)
        model.eval()

        dummy_input = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            model=model,
            args=(dummy_input,),
            f="resnet18.onnx",
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            dynamo=False,
        )
        ```

    === "PyTorch-lightning"

        ```python
        import torch
        import torchvision
        import pytorch_lightning as pl
        import onnx
        import onnxruntime

        class LitModel(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
                self.model.eval()

            def forward(self, x):
                return self.model(x)

        model = LitModel()
        model.eval()

        dummy_input = torch.randn(1, 3, 224, 224)
        model.to_onnx(
            file_path="resnet18.onnx",
            input_sample=dummy_input,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
        )
        ```

    Export a model of your own choice to ONNX or just try to export the `resnet18` model as shown in the examples above,
    and confirm that the model was exported by checking that the file exists. Can you figure out what is meant by
    `dynamic_axes` and `dynamic_shapes`?

    ??? success "Solution"

        The `dynamic_axes` argument is used to specify which axes of the input tensor that should be considered dynamic.
        This is useful when the model can accept inputs of different sizes, e.g. when the model is used in a dynamic
        batching scenario. In the examples above we have specified that the first axis of the input tensor should be
        considered dynamic, meaning that the model can accept inputs of different batch sizes. The `dynamic_shapes`
        argument serves the same purpose, but is used by the newer `dynamo`-based exporter instead (and its keys refer to
        the names of the model arguments instead of the input names). While it may be tempting
        to specify all axes as dynamic, this can lead to slower inference times because the ONNX runtime will
        not be able to optimize the computational graph as well.

3. Check that the model was correctly exported by loading it using the `onnx` package and afterwards check the graph
    of the model using the following code:

    ```python
    import onnx
    model = onnx.load("resnet18.onnx")
    onnx.checker.check_model(model)
    print(onnx.helper.printable_graph(model.graph))
    ```

4. To get a better understanding of what is actually exported, let's try to visualize the computational graph of the
    model. This can be done using the open-source tool [netron](https://github.com/lutzroeder/netron). You can either
    try it out directly in your [web browser](https://netron.app/) or you can install it locally and then run it:

    ```bash
    uv add netron
    uv run netron resnet18.onnx
    ```

    Can you figure out what method of the model is exported to ONNX?

    ??? success "Solution"

        When a PyTorch model is exported to ONNX, it is only the `forward` method of the model that is exported. This
        means that that is the only method we have access to when we load the model later. Therefore, make sure that the
        `forward` method of your model is implemented in a way that it can be used for inference.

5. After converting a model to ONNX format we can use [ONNX Runtime](https://onnxruntime.ai/docs/) to run it.
    The benefit of this is that ONNX Runtime is able to optimize the computational graph of the model, which can lead
    to faster inference times. Let's try to look into that.

    1. Figure out how to run a model using the ONNX Runtime. Relevant
        [documentation](https://onnxruntime.ai/docs/get-started/with-python.html).

        ??? success "Solution"

            To use the ONNX runtime to run a model, we first need to start an inference session, then extract the input
            and output names of our model and finally run the model. The following code snippet shows how to do this.

            ```python
            import numpy as np
            import onnxruntime as rt
            ort_session = rt.InferenceSession("<path-to-model>")
            input_names = [i.name for i in ort_session.get_inputs()]
            output_names = [i.name for i in ort_session.get_outputs()]
            batch = {input_names[0]: np.random.randn(1, 3, 224, 224).astype(np.float32)}
            out = ort_session.run(output_names, batch)
            ```

    2. Let's experiment with the performance of ONNX vs. PyTorch. Implement a benchmark that measures the time it takes
        to run a model using PyTorch and ONNX. Bonus points if you test for multiple input sizes. To get you started we
        have implemented a timing decorator that you can use to measure the time it takes to run a function.

        ```python
        from statistics import mean, stdev
        import time
        def timing_decorator(func, function_repeat: int = 10, timing_repeat: int = 5):
            """ Decorator that times the execution of a function. """
            def wrapper(*args, **kwargs):
                timing_results = []
                for _ in range(timing_repeat):
                    start_time = time.time()
                    for _ in range(function_repeat):
                        result = func(*args, **kwargs)
                    end_time = time.time()
                    elapsed_time = end_time - start_time
                    timing_results.append(elapsed_time)
                print(f"Avg +- Stddev: {mean(timing_results):0.3f} +- {stdev(timing_results):0.3f} seconds")
                return result
            return wrapper
        ```

        ??? success "Solution"

            ```python linenums="1" title="onnx_benchmark.py"
            --8<-- "s7_deployment/exercise_files/onnx_benchmark.py"
            ```

    3. To get a better understanding of why running the model using the ONNX runtime is usually faster let's try to see
        what happens to the computational graph. By default the ONNX Runtime will apply this optimization in *online*
        mode, meaning that the optimizations are applied when the model is loaded. However, it is also possible to apply
        the optimizations in *offline* mode, such that the optimized model is saved to disk. Below is an example of how
        to do this.

        ```python
        import onnxruntime as rt
        sess_options = rt.SessionOptions()

        # Set graph optimization level
        sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

        # To enable model serialization after graph optimization set this
        sess_options.optimized_model_filepath = "optimized_model.onnx"

        session = rt.InferenceSession("<model_path>", sess_options)
        ```

        Try to apply the optimizations in offline mode and use `netron` to visualize both the original and optimized
        models side by side. Can you see any differences?

        ??? success "Solution"

            You should hopefully see that the optimized model consists of fewer nodes and edges than the original model.
            These nodes are often called fused nodes, because they are the result of multiple nodes being fused
            together. In the image below we have visualized the first part of the computational graph of a resnet18
            model, before and after optimization.

            <figure markdown>
            ![Image](figures/ml_deployment_onnx_optimization.png){ width="600" }
            </figure>

    4. Exporting a model to ONNX is not always perfect out of the box. For the conversion of your PyTorch model to work
        there needs to be a one-to-one correspondence between PyTorch and ONNX operators. The
        [opset number](http://onnx.ai/sklearn-onnx/auto_tutorial/plot_cbegin_opset.html) is important to set correctly
        in ONNX to get the correct operators. If this is not the case, the exported model can lead to a difference in
        results. To check the model, it is therefore also a good idea to check if the difference between the PyTorch
        and ONNX model is within a certain threshold. Implement a simple function that loads the model using PyTorch
        and ONNX and checks if the difference between the two models is within a certain threshold.

        ??? success "Solution"

            The function below should work for a neural network which takes in a single input tensor and returns a
            single output tensor. If this is not the case, you will need to modify the function to fit your model.

            ```python linenums="1" title="onnx_check.py"
            import torch

            def check_onnx_model(
                onnx_model_file: str,
                pytorch_model: torch.nn.Module,
                random_input: torch.Tensor,
                rtol: float = 1e-03,
                atol: float = 1e-05,
            ) -> None:
                import onnxruntime as rt
                import numpy as np

                ort_session = rt.InferenceSession(onnx_model_file)
                ort_inputs = {ort_session.get_inputs()[0].name: random_input.numpy()}
                ort_outs = ort_session.run(None, ort_inputs)
                pytorch_outs = pytorch_model(random_input).detach().numpy()

                assert np.allclose(ort_outs[0], pytorch_outs, rtol=rtol, atol=atol)
            ```

6. As mentioned in the introduction, ONNX is able to run on many different types of hardware and execution engines.
    You can check all the supported providers and the providers that are actually available on your machine by running
    the following code:

    ```python
    import onnxruntime
    print(onnxruntime.get_all_providers())
    print(onnxruntime.get_available_providers())
    ```

    Can you figure out how to set which provider the ONNX runtime should use?

    ??? success "Solution"

        The provider that the ONNX runtime should use can be set by passing the `providers` argument to the
        `InferenceSession` class. A list should be provided, which prioritizes the providers in the order they are
        listed.

        ```python
        import onnxruntime as rt
        provider_list = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        ort_session = rt.InferenceSession("<path-to-model>", providers=provider_list)
        ```

        In this case we will prefer CUDA Execution Provider over CPU Execution Provider if both are available.

7. As you have probably realized in the exercises [on docker](../s3_reproducibility/docker.md), it can take a long time
    to build the kind of containers we are working with and they can be quite large. There is a reason for this and that
    is that PyTorch is a very large framework with a lot of dependencies. ONNX on the other hand is a much smaller
    framework. This kind of makes sense, because PyTorch is a framework that primarily was designed for developing, e.g.
    training models, while ONNX is a framework that is designed for serving models. Let's try to quantify this.

    1. Construct a dockerfile that builds a docker image with PyTorch as a dependency. The dockerfile does not actually
        need to run anything. Repeat the same process for the ONNX runtime. Bonus point for developing a docker
        image that takes a [build arg](https://docs.docker.com/build/guide/build-args/) at build time that specifies
        if the image should be built with CUDA support or not.

        ??? success "Solution"

            The dockerfile for the PyTorch image could look something like this

            ```dockerfile linenums="1" title="inference_pytorch.dockerfile"
            --8<-- "s7_deployment/exercise_files/inference_pytorch.dockerfile"
            ```

            and the dockerfile for the ONNX image could look something like this

            ```dockerfile linenums="1" title="inference_onnx.dockerfile"
            --8<-- "s7_deployment/exercise_files/inference_onnx.dockerfile"
            ```

    2. Build both containers and measure the time it takes to build them. How much faster is it to build the ONNX
        container compared to the PyTorch container?

        ??? success "Solution"

            On unix/linux you can use the [time](https://linuxize.com/post/linux-time-command/) command to measure
            the time it takes to build the containers. Building both images, with and without CUDA support, can be done
            with the following commands:

            ```bash
            time docker build . -t pytorch_inference_cuda:latest -f inference_pytorch.dockerfile \
                --no-cache --build-arg CUDA=true
            time docker build . -t pytorch_inference:latest -f inference_pytorch.dockerfile \
                --no-cache --build-arg CUDA=
            time docker build . -t onnx_inference_cuda:latest -f inference_onnx.dockerfile \
                --no-cache --build-arg CUDA=true
            time docker build . -t onnx_inference:latest -f inference_onnx.dockerfile \
                --no-cache --build-arg CUDA=
            ```

            The `--no-cache` flag is used to ensure that the build process is not cached and ensures a fair comparison.
            On my laptop this respectively took `5m1s`, `1m4s`, `0m43s`, `0m50s` meaning that the ONNX
            container was respectively 7x (with CUDA) and 1.28x (no CUDA) faster to build than the PyTorch container.

    3. Figure out the sizes of the two docker images. This can be done in the terminal by running the `docker images`
        command. How much smaller is the ONNX model compared to the PyTorch model?

        ??? success "Solution"

            As of writing, the docker image containing the PyTorch framework was 5.54GB (with CUDA) and 1.25GB (no CUDA).
            In comparison the ONNX image was 647MB (no CUDA), meaning that it is about 1.94x smaller than the PyTorch
            image. The CUDA-enabled ONNX image is larger than the CPU-only one, because the `onnxruntime-gpu` package
            bundles CUDA support, but it is still smaller than the PyTorch image with CUDA.

8. (Optional) Assuming you have completed the module on [FastAPI](../s7_deployment/apis.md), try creating a small
    FastAPI application that serves a model using the ONNX runtime.

    ??? success "Solution"

        Here is a simple example of how to create a FastAPI application that serves a model using the ONNX runtime.

        ```python linenums="1" title="onnx_fastapi.py"
        --8<-- "s7_deployment/exercise_files/onnx_fastapi.py"
        ```

This completes the exercises on the ONNX format. Do note that one limitation of the ONNX format is that it is based on
[ProtoBuf](https://protobuf.dev/), which is a binary format. A protobuf file can have a maximum size of 2GB, which means
that the `.onnx` format is not enough for very large models. However, through the use of
[external data](https://onnxruntime.ai/docs/tutorials/web/large-models.html) it is possible to circumvent this
limitation.

## Ray Serve

Ray Serve is a framework for serving machine learning models through APIs. It is both backend and model agnostic,
meaning that it can serve PyTorch, TensorFlow and scikit-learn models, or even plain Python code. It is built on top of
[Ray](https://docs.ray.io/en/latest/), a general framework for running Python code over many processes and machines,
which is what allows Ray Serve to run multiple copies of a model and scale their number with the traffic.

Ray was originally developed by the company [Anyscale](https://www.anyscale.com/), which also sells a managed cloud
version of it. This business strategy of having an open-source product and a cloud product is very common in the
machine learning space (HuggingFace, LightningAI, Weights and Biases, etc.), because it allows companies to make money
from the cloud product while still providing a free product to the community. Since October 2025 the open-source
project has been hosted by the
[PyTorch Foundation](https://pytorch.org/blog/pytorch-foundation-welcomes-ray-to-deliver-a-unified-open-source-ai-compute-stack/),
meaning that it is governed by a neutral foundation rather than by a single company.

Let's consider a simple example of how to serve a model using Ray Serve. The following code snippet shows how to serve
a model that uses the `transformers` library to classify the sentiment of a text.

```python title="service.py"
from fastapi import FastAPI
from ray import serve
from transformers import pipeline

EXAMPLE_INPUT = "Luckily the Butlerian Jihad hasn't happened yet, so we are still allowed to deploy thinking machines."

api = FastAPI()


@serve.deployment(ray_actor_options={"num_cpus": 2})
@serve.ingress(api)
class SentimentAnalysis:
    def __init__(self) -> None:
        self.pipeline = pipeline(
            "text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        )

    @api.get("/classify")
    def classify(self, text: str = EXAMPLE_INPUT) -> dict:
        return self.pipeline(text)[0]


app = SentimentAnalysis.bind()
```

In `Ray Serve` we organize our services in classes, where each class is a *deployment* that we want to serve. The two
important parts of the code snippet are the `@serve.deployment` and `@serve.ingress` decorators.

* The `@serve.deployment` decorator is used to specify the resources that the service should use and in general how the
    service should be run. In this case we are specifying that Ray should reserve 2 CPU cores for the service.

* The `@serve.ingress` decorator connects a FastAPI application to the deployment, meaning that we can define the API
    exactly as we did in the [FastAPI module](apis.md). In this case we are specifying that the service should have an
    endpoint called `classify` that takes a string as input and returns the predicted label and score.

The last line turns the class into an application that Ray Serve can run. Because `serve run` has no flag for the
port, we put the port and a 10 second request timeout in a small config file:

```yaml title="config.yaml"
http_options:
  port: 8010
  request_timeout_s: 10

applications:
  - import_path: service:app
```

and then start the service with the following command:

```bash
serve run config.yaml
```

The endpoint is then available at `http://localhost:8010/classify`, and just like in FastAPI the automatically
generated documentation can be found at `http://localhost:8010/docs`.

### ❔ Exercises

In general, we recommend looking through the [docs](https://docs.ray.io/en/latest/serve/index.html) for Ray Serve if
you need help with any of the exercises. We are going to assume that you have done the exercises on ONNX and we are
therefore going to be using `Ray Serve` to serve ONNX models. If you have not done that part, you can still follow
along but you will need to use a PyTorch model instead of an ONNX model.

1. Install Ray Serve. We pin the version, because Ray releases a new version every month or two and the exercises have
    been tested with this one.

    ```bash
    uv add "ray[serve]==2.61.0"
    ```

    Ray on Windows is still in beta, so if you run into problems we recommend using
    [WSL](https://learn.microsoft.com/en-us/windows/wsl/install) instead.

2. You are in principle free to serve any model you like, but we recommend just using a
    [torchvision](https://pytorch.org/vision/stable/index.html) model as in the ONNX exercises. Write your first service
    in `Ray Serve` that serves a model of your choice. Because the API is defined with FastAPI, the input and output
    are sent as JSON, meaning that the image has to be converted to a nested list before it is sent. Secondly, write a
    client that can send a request to the service and print the result. Here we recommend using the `requests` library,
    as in the [FastAPI module](apis.md).

    ??? success "Solution"

        The following implements a simple Ray Serve service that serves an ONNX resnet18 model. The service expects the
        input to be a nested list of shape `(batch, 3, 224, 224)` and returns the output of the model as a nested list.

        ```python linenums="1" title="rayserve_service.py"
        --8<-- "s7_deployment/exercise_files/rayserve_service.py"
        ```

        The service can be served using the following config file and command:

        ```yaml title="rayserve_config.yaml"
        --8<-- "s7_deployment/exercise_files/rayserve_config.yaml"
        ```

        ```bash
        serve run rayserve_config.yaml
        ```

        To test that the service works the following client can be used:

        ```python linenums="1" title="rayserve_client.py"
        --8<-- "s7_deployment/exercise_files/rayserve_client.py"
        ```

3. We are now going to look at features where `Ray Serve` really sets itself apart from `FastAPI`. The first is
    *dynamic batching*. As you are hopefully aware, modern machine learning models can process multiple samples at the
    same time and in doing so increase the throughput of the model. When we train a model we often set a fixed
    batch size, however we cannot do that when serving the model because that would mean that we would have to wait for
    the batch to be full before we can process it. *Dynamic batching* simply refers to the process where we specify a
    *maximum batch size* and also a *timeout*. When either the batch is full or the timeout is reached, however many
    samples we have collected are sent to the model for processing. This can be a very powerful feature because it
    allows us to process samples as soon as they arrive, while still taking advantage of the increased throughput of
    batching.

    <figure markdown>
    ![Image](figures/ml_deployment_dynamic_batching.svg){ width="700" }
    <figcaption>
    The overall idea of dynamic batching. Incoming requests are collected into batches, and a batch is sent to the model
    when either it is full or a timeout is reached.
    </figcaption>
    </figure>

    1. Look through the
        [documentation on dynamic batching](https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html) and
        add dynamic batching to your service from the previous exercise. Make sure your service works as expected by
        testing it with the client from the previous exercise.

        ??? success "Solution"

            ```python linenums="1" title="rayserve_service_batching.py"
            --8<-- "s7_deployment/exercise_files/rayserve_service_batching.py"
            ```

            We use a maximum batch size of 5, because by default each replica only handles 5 requests at the same time
            (`max_ongoing_requests=5`). Remember to change the `import_path` in the config file to
            `rayserve_service_batching:app` before running `serve run rayserve_config.yaml`.

    2. Try to measure the throughput and response time of your model with and without dynamic batching. Assuming that you
        have completed the [module on testing APIs](testing_apis.md) and therefore are familiar with the `locust`
        framework, we recommend that you write a simple locustfile and use the `locust` command to measure the
        throughput and response time of your model.

        ??? success "Solution"

            The following locust file can be used to measure the throughput and response time of the model with and
            without dynamic batching

            ```python linenums="1" title="locustfile_rayserve.py"
            --8<-- "s7_deployment/exercise_files/locustfile_rayserve.py"
            ```

            and then the following command can be used to measure the throughput and response time of the model

            ```bash
            locust -f locustfile_rayserve.py --host http://localhost:8010 --headless -u 100 -r 10 -t 60s
            ```

            We use 100 users to keep the server busy. With too few users the server can easily keep up, and the
            throughput will be about the same with and without dynamic batching.

            You should hopefully see that the throughput (`req/s`) is higher and the median response time (`Med`) is
            lower when dynamic batching is enabled, but the speedup is largely dependent on the model you are running,
            the configuration of the dynamic batching and the hardware you are running on.

            On my machine the throughput went from about 25 to 28 requests per second and the median response time went
            from about 2.5 to 1.9 seconds when dynamic batching was enabled.

4. (Optional, requires GPU) Look through the
    [documentation for inference on GPU](https://docs.ray.io/en/latest/serve/resource-allocation.html) and add this
    to your service. Check that your service works as expected by testing it with the client from the previous
    exercise and make sure you are seeing a speedup when running on the GPU.

    ??? success "Solution"

        A simple change to the `serve.deployment` decorator is all that is needed to run the model on the GPU.
        Because we are serving an ONNX model, we also need to replace `onnxruntime` with `onnxruntime-gpu` and tell
        the `InferenceSession` to run on the GPU.

        ```bash
        uv remove onnxruntime && uv add "onnxruntime-gpu[cuda,cudnn]"
        ```

        ```python
        from onnxruntime import InferenceSession, preload_dlls

        @serve.deployment(ray_actor_options={"num_gpus": 1})
        @serve.ingress(api)
        class ImageClassifier:
            def __init__(self) -> None:
                preload_dlls()
                self.model = InferenceSession("model.onnx", providers=["CUDAExecutionProvider"])
        ```

        Without `preload_dlls()` the CUDA libraries are not found and `onnxruntime` falls back to the CPU, which you
        can see from a `Failed to create CUDAExecutionProvider` warning in the log.

5. Another way to speed up the inference is to just use multiple replicas. This duplicates the server over multiple
    processes taking advantage of modern multi-core CPUs. This is similar to running the `uvicorn` command with the
    `--workers` flag for FastAPI applications. Implement multiple replicas in your service and test that it works as
    expected by testing it with the client from the previous exercise. Also test that you are seeing a speedup when
    running with multiple replicas.

    ??? success "Solution"

        Multiple replicas can be added to the `serve.deployment` decorator as shown below.

        ```python
        @serve.deployment(num_replicas=4)
        class MyService:
            # Service implementation
        ```

        By default `onnxruntime` uses all CPU cores for a single prediction, meaning that the replicas fight over the
        same cores. Therefore, limit the number of threads of each replica by passing a `SessionOptions` object from
        `onnxruntime` to the `InferenceSession`.

        ```python
        options = SessionOptions()
        options.intra_op_num_threads = 2  # number of cores / number of replicas
        self.model = InferenceSession("model.onnx", sess_options=options)
        ```

        Note that `ray_actor_options={"num_cpus": 2}` does not do the same for `onnxruntime`, because it tells Ray how
        many cores to reserve for each replica and not how many the replica is allowed to use.

        Alternatively, you can set `autoscaling_config` to let Ray add and remove replicas depending on the traffic,
        which you can follow with `serve status`. By default replicas are only removed 10 minutes after the traffic
        drops.

        ```python
        @serve.deployment(autoscaling_config={"min_replicas": 1, "max_replicas": 4, "upscale_delay_s": 5})
        class MyService:
            # Service implementation
        ```

        The speedup depends on the model you are serving, the hardware you are running on and the number of replicas you
        are using, but it should be higher than using a single replica.

6. In addition to increasing the throughput of your deployments `Ray Serve` can also help with ML applications that
    require some kind of composition of multiple models. It is very normal in production setups to have multiple models
    that either

    * Run in a sequence, e.g., the output of one model is the input of another model. You may have a preprocessing
        service that preprocesses the data before it is sent to a model that makes a prediction.
    * Run concurrently, e.g., you have multiple models that are run at the same time and the outputs of all the models
        are combined to make a prediction. Ensemble models are a good example of this.

    `Ray Serve` makes it easy to
    [compose multiple models together](https://docs.ray.io/en/latest/serve/model-composition.html).

    1. Implement two services that run in a sequence, e.g., the output of one service is used as the input to another
        service. As an example you can implement either some pre- or post-processing service that is used in conjunction
        with the model you have implemented in the previous exercises.

        ??? success "Solution"

            The following code snippet shows how to implement two services that run in sequence. The `UploadFile` input
            requires the `python-multipart` package, which can be installed with `uv add python-multipart`.

            ```python linenums="1" title="rayserve_service_composition_sequential.py"
            --8<-- "s7_deployment/exercise_files/rayserve_service_composition_sequential.py"
            ```

            Because the service takes an image file instead of a list, it can be tested with
            `curl -F "image_file=@my_cat.jpg" http://localhost:8010/predict`. Each service can be scaled independently,
            e.g., `ImagePreprocessor.options(num_replicas=2).bind()` would run two replicas of the preprocessing service
            but still only one replica of the model.

    2. Implement three services, where two of them run concurrently and the outputs of both services are combined in the
        third service to make a prediction. As an example you can expand your previous service to serve two different
        models and then implement a third service that combines the outputs of both models to make a prediction.

        ??? success "Solution"

            The following code snippet shows how to implement a service that consists of two concurrent services. The
            example assumes that two models called `model_a.onnx` and `model_b.onnx` are available.

            ```python linenums="1" title="rayserve_service_composition_concurrent.py"
            --8<-- "s7_deployment/exercise_files/rayserve_service_composition_concurrent.py"
            ```

    3. (Optional) Implement a server that consists of both sequential and concurrent services.

7. Similar to deploying a FastAPI application to the cloud, deploying a `Ray Serve` application to the cloud
    often requires you to first containerize the application. Take any service from the previous exercises and try to
    containerize it by writing a `dockerfile`.

    ??? success "Solution"

        The following `dockerfile` can be used to containerize the very first service we implemented in this set of
        exercises. The `model.onnx*` pattern makes sure that `model.onnx.data` is also copied, if your model was
        exported with one.

        ```dockerfile linenums="1" title="rayserve_service.dockerfile"
        FROM ghcr.io/astral-sh/uv:python3.11-trixie-slim
        WORKDIR /app
        COPY rayserve_service.py .
        COPY rayserve_config.yaml .
        COPY model.onnx* .
        RUN uv pip install --system onnxruntime numpy "ray[serve]==2.61.0"
        CMD ["serve", "run", "rayserve_config.yaml"]
        ```

        The container can then be built and started with the following commands, after which the service can be
        tested with the client from the previous exercises.

        ```bash
        docker build . -t rayserve_service:latest -f rayserve_service.dockerfile
        docker run -p 8010:8010 rayserve_service:latest
        ```

8. Finally, let's deploy the container to the cloud. We use a virtual machine instead of Cloud Run, because Cloud Run
    does its own scaling by starting more containers, whereas we want to see `Ray Serve` scale the number of replicas.

    1. Add autoscaling with at most 2 replicas to your service, as in the exercise on replicas, and rebuild the
        container. Then push it to the Artifact Registry, as you did in the
        [module on using the cloud](../s6_the_cloud/using_the_cloud.md).

        ??? success "Solution"

            Change the decorator in `rayserve_service.py` to

            ```python
            @serve.deployment(autoscaling_config={"min_replicas": 1, "max_replicas": 2, "upscale_delay_s": 5})
            ```

            and then build and push the container:

            ```bash
            docker build . -t rayserve_service:latest -f rayserve_service.dockerfile
            docker tag rayserve_service:latest \
                <region>-docker.pkg.dev/<project-id>/<registry-name>/rayserve_service:latest
            docker push <region>-docker.pkg.dev/<project-id>/<registry-name>/rayserve_service:latest
            ```

    2. Create a virtual machine that runs the container when it starts. Use the machine type `e2-medium`, because the
        2 GB of memory in an `e2-small` is too tight for `Ray`. You also need a firewall rule that opens port 8010,
        because only a few ports, such as the one for SSH, are open by default.

        ??? success "Solution"

            We use the Container-Optimized OS from Google, which comes with Docker installed. The following startup
            script gives Docker access to the Artifact Registry and starts the container:

            ```bash title="startup.sh"
            #!/bin/bash
            export HOME=/home/rayserve && mkdir -p $HOME
            docker-credential-gcr configure-docker --registries=<region>-docker.pkg.dev
            docker run -d --name rayserve -p 8010:8010 \
                <region>-docker.pkg.dev/<project-id>/<registry-name>/rayserve_service:latest
            ```

            The firewall rule and the virtual machine are then created with:

            ```bash
            gcloud compute firewall-rules create rayserve-8010 --allow tcp:8010 --target-tags rayserve
            gcloud compute instances create rayserve-demo \
                --zone=europe-west1-b \
                --machine-type=e2-medium \
                --image-family=cos-stable \
                --image-project=cos-cloud \
                --tags=rayserve \
                --metadata-from-file=startup-script=startup.sh
            ```

            If the virtual machine is not allowed to pull the container, its service account is missing the
            `roles/artifactregistry.reader` role.

    3. Replace `localhost` in your client with the external IP of the virtual machine, which is printed when it is
        created, and check that you get a prediction. It takes a minute or two before the service is ready.

    4. Use `locust` to send a burst of requests to the service. While it is running, log in to the virtual machine and
        use `serve status` to check that a second replica is started.

        ??? success "Solution"

            Start the burst from your own computer:

            ```bash
            locust -f locustfile_rayserve.py --host http://<external-ip>:8010 --headless -u 20 -r 10 -t 60s
            ```

            and run the following command in another terminal a few times while it is running:

            ```bash
            gcloud compute ssh rayserve-demo --zone=europe-west1-b --command="docker exec rayserve serve status"
            ```

            Under `replica_states` you should see `RUNNING: 1` change to `RUNNING: 2` after 10-20 seconds. There is no
            room for more replicas, because each of them reserves one CPU core and the machine only has two.

    5. Delete the virtual machine and the firewall rule again. The virtual machine costs around 0.04 USD per hour for
        as long as it is running, and the firewall rule leaves the port open to the whole internet.

        ??? success "Solution"

            ```bash
            gcloud compute instances delete rayserve-demo --zone=europe-west1-b
            gcloud compute firewall-rules delete rayserve-8010
            ```

    !!! info "Scaling beyond a single machine"

        On a single virtual machine, the number of replicas is limited by the size of the machine. `Ray` can also run on
        multiple machines, either by using
        [`ray up`](https://docs.ray.io/en/latest/cluster/vms/getting-started.html) to start a cluster of virtual
        machines, or by using [KubeRay](https://docs.ray.io/en/latest/cluster/kubernetes/index.html) to run on
        Kubernetes.

This completes the exercises on the `Ray Serve` framework. Two things we did not cover are task queues, for use cases
that have a very long running time, and loading the served model from a model registry instead of a local file. For the
latter, have a look at the W&B Registry from the [logging module](../s4_debugging_and_logging/logging.md).

## 🧠 Knowledge check

1. How would you export a `scikit-learn` model to ONNX? What method is exported when you export a `scikit-learn` model to
    ONNX?

    ??? success "Solution"

        It is possible to export a `scikit-learn` model to ONNX using the `sklearn-onnx` package. The following code
        snippet shows how to export a `scikit-learn` model to ONNX.

        ```python
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        from skl2onnx import to_onnx

        model = RandomForestClassifier(n_estimators=2)
        model.fit(np.random.randn(20, 4).astype(np.float32), np.random.randint(0, 2, size=20))

        onx = to_onnx(model, np.random.randn(1, 4).astype(np.float32))
        with open("model.onnx", "wb") as f:
            f.write(onx.SerializeToString())
        ```

        The method that is exported when you export a `scikit-learn` model to ONNX is the `predict` method.

2. In your own words, describe what the concept of *computational graph* means.

    ??? success "Solution"

        A computational graph is a way to represent the mathematical operations that are performed in a model. It is
        essentially a graph where the nodes are the operations and the edges are the data that is passed between them.
        The computational graph normally represents the forward pass of the model and is the reason that we can easily
        backpropagate through the model to train it, because the graph contains all the necessary information to
        calculate the gradients of the model.

3. In your own words, explain why fusing operations together in the computational graph often leads to better
    performance.

    ??? success "Solution"

        Each time we want to do a computation, the data needs to be loaded from memory into the CPU/GPU. This is a
        slow process and the more operations we have, the more times we need to load the data. By fusing operations
        together, we can reduce the number of times we need to load the data, because we can do multiple operations
        on the same data before we need to load new data.

This ends the module on tools specifically designed for serving machine learning models. As stated in the beginning of
the module, there are a lot of different tools that can be used to serve machine learning models and the choice of tool
often depends on the specific use case. In general, we recommend that whenever you want to serve a machine learning
model, you try out a few different frameworks and see which one fits your use case best.
