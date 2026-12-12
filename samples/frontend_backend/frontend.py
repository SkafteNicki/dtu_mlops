import os

import pandas as pd
import requests
import streamlit as st
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import run_v2


@st.cache_resource
def get_backend_url():
    """Get the URL of the backend service.

    Uses the BACKEND environment variable if it is set (e.g. when running locally), otherwise looks up the URL of
    the Cloud Run service called "backend".
    """
    if backend := os.environ.get("BACKEND"):
        return backend
    try:
        parent = "projects/my-personal-mlops-project/locations/europe-west1"
        client = run_v2.ServicesClient()
        for service in client.list_services(parent=parent):
            if service.name.split("/")[-1] == "backend":
                return service.uri
    except (DefaultCredentialsError, GoogleAPIError):  # e.g. no Google Cloud credentials available
        return None
    return None


def classify_image(image, backend):
    """Send the image to the backend for classification."""
    predict_url = f"{backend}/predict"
    response = requests.post(predict_url, files={"file": image}, timeout=10)
    if response.status_code == 200:
        return response.json()
    return None


def main() -> None:
    """Main function of the Streamlit frontend."""
    backend = get_backend_url()
    if backend is None:
        msg = "Backend service not found. Set the BACKEND environment variable to the URL of the backend."
        raise ValueError(msg)

    st.title("Image Classification")

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None and st.button("Classify"):
        image = uploaded_file.read()
        result = classify_image(image, backend=backend)

        if result is not None:
            prediction = result["prediction"]
            probabilities = result["probabilities"]

            # show the image and prediction
            st.image(image, caption="Uploaded Image")
            st.write("Prediction:", prediction)

            # make a nice bar chart
            top_indices = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)[:10]
            data = {
                "Class": [f"Class {i}" for i in top_indices],
                "Probability": [probabilities[i] for i in top_indices],
            }
            df = pd.DataFrame(data)
            df.set_index("Class", inplace=True)
            st.bar_chart(df, y="Probability")
        else:
            st.write("Failed to get prediction")


if __name__ == "__main__":
    main()
