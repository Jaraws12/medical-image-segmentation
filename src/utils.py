import cv2
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


def preprocess_image(image_path):

    print("Image path:", image_path)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    print("Image loaded:", image is not None)

    augmented = transform(image=image)

    image = augmented["image"]

    image = image.unsqueeze(0)

    return image


transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(
        mean=(0.5,),
        std=(0.5,)
    ),
    ToTensorV2()
])


def preprocess_image(image_path):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    augmented = transform(image=image)

    image = augmented["image"]

    image = image.unsqueeze(0)

    return image