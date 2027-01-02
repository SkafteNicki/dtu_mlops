import asyncio

import numpy as np
from fastapi import FastAPI
from onnxruntime import InferenceSession
from ray import serve
from ray.serve.handle import DeploymentHandle

api = FastAPI()


@serve.deployment
class ImageClassifierModelA:
    """Image classifier deployment using ONNX model."""

    def __init__(self) -> None:
        self.model = InferenceSession("model_a.onnx")

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Predict the class of the input image."""
        output = self.model.run(None, {"input": image.astype(np.float32)})
        return output[0]


@serve.deployment
class ImageClassifierModelB:
    """Image classifier deployment using ONNX model."""

    def __init__(self) -> None:
        self.model = InferenceSession("model_b.onnx")

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Predict the class of the input image."""
        output = self.model.run(None, {"input": image.astype(np.float32)})
        return output[0]


@serve.deployment
@serve.ingress(api)
class ImageClassifier:
    """Image classifier service combining two ONNX models."""

    def __init__(self, model_a: DeploymentHandle, model_b: DeploymentHandle) -> None:
        self.model_a = model_a
        self.model_b = model_b

    @api.post("/predict")
    async def predict(self, image: list[list[list[list[float]]]]) -> list[list[float]]:
        """Predict the class of the input image."""
        image = np.array(image, dtype=np.float32)
        result_a, result_b = await asyncio.gather(
            self.model_a.predict.remote(image), self.model_b.predict.remote(image)
        )
        return ((result_a + result_b) / 2).tolist()


app = ImageClassifier.bind(ImageClassifierModelA.bind(), ImageClassifierModelB.bind())
