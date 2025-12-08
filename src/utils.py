import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset


def load_handwritten_dataset(train_path, test_path):
    """
    Load handwritten digit dataset from .npz files.

    Args:
        train_path (str): Path to training data .npz file
        test_path (str): Path to test data .npz file

    Returns:
        tuple: (X_train, y_train, X_test, y_test) where:
            - X_train: Training images array
            - y_train: Training labels array
            - X_test: Test images array
            - y_test: Test labels array
    """
    data_train = np.load(train_path)
    X_train, y_train = data_train['images'], data_train['label']

    data_test = np.load(test_path)
    X_test, y_test = data_test['images'], data_test['label']

    return X_train, y_train, X_test, y_test


def normalize_images(images, mean=None, std=None):
    """
    Normalize images using z-score normalization.

    Transforms images to have approximately zero mean and unit variance.
    If mean and std are not provided, they are computed from the input images.

    Args:
        images (np.ndarray): Input images to normalize
        mean (float, optional): Mean value for normalization. If None, computed from images
        std (float, optional): Standard deviation for normalization. If None, computed from images

    Returns:
        tuple: (normalized_images, mean, std) where:
            - normalized_images: Normalized image array
            - mean: Mean value used for normalization
            - std: Standard deviation used for normalization
    """
    if mean is None:
        mean = images.mean()
    if std is None:
        std = images.std()

    normalized = (images - mean) / (std + 1e-8)

    return normalized, mean, std


def create_data_loaders(
    X_train,
    y_train,
    X_test,
    y_test,
    batch_size: int = 64,
    shuffle: bool = True,
    seed: int | None = None,
):
    """
    Create PyTorch DataLoaders for training and test datasets.

    Converts numpy arrays to PyTorch tensors and wraps them in DataLoader objects
    for efficient batch processing during training.

    Args:
        X_train (np.ndarray): Training images
        y_train (np.ndarray): Training labels
        X_test (np.ndarray): Test images
        y_test (np.ndarray): Test labels
        batch_size (int, optional): Number of samples per batch. Default: 64
        shuffle (bool, optional): Whether to shuffle training data. Default: True
        seed (int, optional): Random seed for reproducible shuffling. Default: None

    Returns:
        tuple: (train_loader, test_loader) where:
            - train_loader: DataLoader for training data
            - test_loader: DataLoader for test data
    """
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    if seed is not None and shuffle:
        g = torch.Generator()
        g.manual_seed(seed)
    else:
        g = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=g,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader


def save_model(model, path, optimizer=None, epoch=None, metadata=None):
    """
    Save model checkpoint to disk.

    Saves model state dict and optionally optimizer state, epoch number,
    and additional metadata to a file.

    Args:
        model (nn.Module): PyTorch model to save
        path (str): File path where model will be saved
        optimizer (torch.optim.Optimizer, optional): Optimizer to save. Default: None
        epoch (int, optional): Current epoch number. Default: None
        metadata (dict, optional): Additional metadata to save. Default: None
    """
    save_dict = {
        'model_state_dict': model.state_dict(),
    }

    if optimizer is not None:
        save_dict['optimizer_state_dict'] = optimizer.state_dict()

    if epoch is not None:
        save_dict['epoch'] = epoch

    if metadata is not None:
        save_dict['metadata'] = metadata

    torch.save(save_dict, path)
    print(f"Model saved to {path}")


def load_model(model, path, optimizer=None, device='cpu'):
    """
    Load model checkpoint from disk.

    Loads model state dict and optionally optimizer state from a saved checkpoint file.

    Args:
        model (nn.Module): PyTorch model to load weights into
        path (str): File path to load checkpoint from
        optimizer (torch.optim.Optimizer, optional): Optimizer to load state into. Default: None
        device (str, optional): Device to map tensors to. Default: 'cpu'

    Returns:
        dict: Checkpoint dictionary containing model state and any saved metadata
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    print(f"Model loaded from {path}")

    return checkpoint
