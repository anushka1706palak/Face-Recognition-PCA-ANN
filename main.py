import numpy as np
import matplotlib.pyplot as plt # type: ignore
from sklearn.model_selection import train_test_split

from utils import load_dataset # type: ignore
from pca_eigenfaces import PCAEigenFaces # type: ignore
from ann_model import SimpleANN # type: ignore


DATASET_PATH = "dataset/faces"


def run_experiment(k):
    
    faces, labels, names = load_dataset(DATASET_PATH)

    X_train_idx, X_test_idx = train_test_split(
        np.arange(faces.shape[1]),
        test_size=0.4,
        stratify=labels,
        random_state=42
    )

    train_faces = faces[:, X_train_idx]
    test_faces = faces[:, X_test_idx]

    train_labels = labels[X_train_idx]
    test_labels = labels[X_test_idx]

    # PCA
    pca = PCAEigenFaces(k=k)
    train_signatures = pca.fit(train_faces)

    # ANN
    ann = SimpleANN(
        input_size=k,
        hidden_size=64,
        output_size=len(np.unique(labels)),
        lr=0.01
    )

    ann.train(train_signatures, train_labels, epochs=400)

    # ---------------- TESTING ----------------
    predictions = []
    threshold = 3000

    for i in range(test_faces.shape[1]):

        omega = pca.project(test_faces[:, i])

        min_dist = pca.distance_from_database(
            omega,
            train_signatures
        )

        if min_dist > threshold:
            predictions.append(-1)
        else:
            pred = ann.predict(omega)
            predictions.append(pred[0])

    # -------- OUTSIDE LOOP --------
    predictions = np.array(predictions)

    valid_idx = predictions != -1
    acc = np.mean(predictions == test_labels) * 100


    return acc



if __name__ == "__main__":

    k_values = [5, 10, 15, 20, 30, 40]
    accuracies = []

    for k in k_values:
        acc = run_experiment(k)
        accuracies.append(acc)
        print(f"k={k} -> Accuracy={acc:.2f}%")

    # plot graph (PDF requirement)
    plt.plot(k_values, accuracies, marker='o')
    plt.xlabel("k value")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy vs k")
    plt.grid(True)
    plt.show()
