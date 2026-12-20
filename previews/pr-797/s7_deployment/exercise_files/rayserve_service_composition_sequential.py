import io

import numpy as np
from fastapi import FastAPI, UploadFile
from onnxruntime import InferenceSession
from PIL import Image
from ray import serve
from ray.serve.handle import DeploymentHandle

api = FastAPI()


@serve.deployment
class ImagePreprocessor:
    """Image preprocessor deployment."""

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Preprocess the input image."""
        image = Image.open(io.BytesIO(image_bytes))
        image = image.resize((224, 224))
        image = np.array(image)
        image = np.transpose(image, (2, 0, 1))
        return np.expand_dims(image, axis=0)


@serve.deployment
@serve.ingress(api)
class ImageClassifier:
    """Image classifier service using ONNX model."""

    def __init__(self, preprocessor: DeploymentHandle) -> None:
        self.preprocessor = preprocessor
        self.model = InferenceSession("model.onnx")

    @api.post("/predict")
    async def predict(self, image_file: UploadFile) -> list[list[float]]:
        """Predict the class of the input image."""
        image = await self.preprocessor.preprocess.remote(await image_file.read())
        output = self.model.run(None, {"input": image.astype(np.float32)})
        return output[0].tolist()


app = ImageClassifier.bind(ImagePreprocessor.bind())
