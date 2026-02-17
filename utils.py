import os
import cv2
import numpy as np


def load_dataset(dataset_path, img_size=(100, 100)):
    """
    Load images.
    Folder structure:
    dataset/
        person1/
            img1.jpg
        person2/
            img1.jpg
    """

    faces = []
    labels = []
    label_names = []

    for label_id, person_name in enumerate(sorted(os.listdir(dataset_path))):
        person_path = os.path.join(dataset_path, person_name)

        if not os.path.isdir(person_path):
            continue

        label_names.append(person_name)

        for file in os.listdir(person_path):
            img_path = os.path.join(person_path, file)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, img_size)
            img = img.flatten().astype(np.float64)

            faces.append(img)
            labels.append(label_id)

    faces = np.array(faces).T   # shape = (mn, p)
    labels = np.array(labels)

    return faces, labels, label_names
