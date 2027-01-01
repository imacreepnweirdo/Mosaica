"""
Downloads the face detection model, once (230 KB):

    python -m mosaica.faces.fetch_model

It is YuNet from the OpenCV Zoo, OpenCV's own collection of models (MIT
license). The model has to fit the installed OpenCV; this one is for OpenCV 5.

The file is not in git. Its checksum is compared with the one published in the
OpenCV Zoo, so a damaged or swapped file is never saved.
"""

import hashlib
import os
import urllib.request

MODEL_NAME = "face_detection_yunet_2026may.onnx"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_NAME)
# The long number is a fixed version of the collection, so the file cannot change later.
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4"
             "/models/face_detection_yunet/" + MODEL_NAME)
MODEL_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"


def fetch_model():
    with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != MODEL_SHA256:
        raise ValueError("the download is not the file we expected (wrong checksum), so it was not saved")
    with open(MODEL_PATH, "wb") as f:
        f.write(contents)


if __name__ == "__main__":
    fetch_model()
    print("saved", MODEL_PATH)
