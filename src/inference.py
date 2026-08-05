import cv2
import torch
import time
import numpy as np

from src.utils import preprocess_image


def segment_image(model, device, image_path):

    original = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    image = preprocess_image(image_path)

    image = image.to(device)

    start = time.time()

    with torch.no_grad():

        prediction = model(image)

        prediction = torch.sigmoid(prediction)

        prediction = (prediction > 0.5).float()

    inference_time = time.time() - start

    prediction = prediction.squeeze().cpu().numpy()

    prediction = cv2.resize(
        prediction,
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    overlay = cv2.cvtColor(
        original,
        cv2.COLOR_GRAY2RGB
    )

    overlay[prediction == 1] = [255, 0, 0]

    lung_pixels = np.sum(prediction)

    total_pixels = prediction.size

    lung_percentage = (lung_pixels / total_pixels) * 100

    return (
        original,
        prediction,
        overlay,
        inference_time,
        lung_percentage
    )