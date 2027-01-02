import numpy as np
from fastapi import FastAPI
from onnxruntime import InferenceSession
from ray import serve

api = FastAPI()


@serve.deployment
@serve.ingress(api)
class ImageClassifier:
    """Image classifier service using ONNX model."""

    def __init__(self) -> None:
        self.model = InferenceSession("model.onnx")

    @api.post("/predict")
    def predict(self, image: list[list[list[list[float]]]]) -> list[list[float]]:
        """Predict the class of the input image."""
        output = self.model.run(None, {"input": np.array(image, dtype=np.float32)})
        return output[0].tolist()


app = ImageClassifier.bind()
