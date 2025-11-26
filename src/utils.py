"""
General Utility Functions

Helper functions for data loading, preprocessing, and general utilities.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset


def load_handwritten_dataset(train_path, test_path):
    """
    Load the handwritten digit dataset.

    Args:
        train_path (str): Path to training dataset .npz file
        test_path (str): Path to test dataset .npz file

    Returns:
        tuple: (Xtr, ytr, Xtest, ytest) as numpy arrays
    """
    dtr = np.load(train_path)
    Xtr, ytr = dtr['images'], dtr['label']

    dtest = np.load(test_path)
    Xtest, ytest = dtest['images'], dtest['label']

    return Xtr, ytr, Xtest, ytest


def normalize_images(images, mean=None, std=None):
    """
    Normalize images to zero mean and unit variance.

    Args:
        images (numpy.ndarray): Input images
        mean (float, optional): Mean for normalization
        std (float, optional): Standard deviation for normalization

    Returns:
        tuple: (normalized_images, mean, std)
    """
    if mean is None:
        mean = images.mean()
    if std is None:
        std = images.std()

    normalized = (images - mean) / (std + 1e-8)

    return normalized, mean, std


# e.g. src/utils.py (or wherever you keep it)

import torch
from torch.utils.data import TensorDataset, DataLoader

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
    Create PyTorch DataLoaders from numpy arrays.

    If seed is not None and shuffle=True, shuffling will be reproducible.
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
    Save model weights and training state.

    Args:
        model (nn.Module): Model to save
        path (str): Path to save the model
        optimizer: Optimizer state (optional)
        epoch (int): Current epoch (optional)
        metadata (dict): Additional metadata to save (optional)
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
    Load model weights and training state.

    Args:
        model (nn.Module): Model instance to load weights into
        path (str): Path to saved model
        optimizer: Optimizer to load state into (optional)
        device: Device to load model to

    Returns:
        dict: Loaded checkpoint dictionary
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    print(f"Model loaded from {path}")

    return checkpoint
