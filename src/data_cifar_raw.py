# src/data_cifar_raw.py

import numpy as np
import pickle
import os


def load_cifar10_batch(path):
    """Load a single CIFAR batch file."""
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="latin1")

    data = batch["data"]      # shape: (10000, 3072)
    labels = batch["labels"]  # list of ints

    # Reshape to (10000, 32, 32, 3)
    data = data.reshape(-1, 3, 32, 32)
    data = np.transpose(data, (0, 2, 3, 1))  # channel-last format

    return data, np.array(labels)


def load_cifar10_from_raw(root="cifar_data/cifar-10-batches-py"):
    """
    Load CIFAR-10 from the raw Python batch files located in:
        cifar_data/cifar-10-batches-py/
    Returns:
        X_train, y_train, X_test, y_test
    """

    xs = []
    ys = []

    # Load training batches 1..5
    for i in range(1, 6):
        batch_path = os.path.join(root, f"data_batch_{i}")
        X, y = load_cifar10_batch(batch_path)
        xs.append(X)
        ys.append(y)

    X_train = np.concatenate(xs, axis=0)  # (50000, 32, 32, 3)
    y_train = np.concatenate(ys, axis=0)  # (50000,)

    # Load test batch
    test_path = os.path.join(root, "test_batch")
    X_test, y_test = load_cifar10_batch(test_path)

    return X_train.astype("float32") / 255.0, y_train.astype("int64"), \
           X_test.astype("float32") / 255.0, y_test.astype("int64")
