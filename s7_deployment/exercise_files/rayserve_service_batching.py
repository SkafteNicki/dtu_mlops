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
    async def predict(self, image: list[list[list[list[float]]]]) -> list[list[float]]:
        """Predict the class of the input image."""
        return await self.predict_batch(np.array(image, dtype=np.float32))

    @serve.batch(max_batch_size=5, batch_wait_timeout_s=0.05)
    async def predict_batch(self, images: list[np.ndarray]) -> list[list[list[float]]]:
        """Predict the class of a batch of images, collected from multiple requests."""
        sizes = [len(image) for image in images]
        output = self.model.run(None, {"input": np.concatenate(images)})[0]
        return [o.tolist() for o in np.split(output, np.cumsum(sizes)[:-1])]


app = ImageClassifier.bind()
