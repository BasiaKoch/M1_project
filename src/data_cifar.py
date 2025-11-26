import numpy as np

def load_cifar10_np_local(path="cifar_data/cifar10.npz"):
    """
    Load CIFAR-10 dataset from a locally stored .npz file.

    The .npz must contain:
        x_train, y_train, x_test, y_test
    """
    data = np.load(path)
    
    X_train = data["x_train"].astype("float32") / 255.0
    y_train = data["y_train"].astype("int64")
    
    X_test  = data["x_test"].astype("float32") / 255.0
    y_test  = data["y_test"].astype("int64")
    
    return X_train, y_train, X_test, y_test
