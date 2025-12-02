import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset


def load_handwritten_dataset(train_path, test_path):
    data_train = np.load(train_path)
    X_train, y_train = data_train['images'], data_train['label']

    data_test = np.load(test_path)
    X_test, y_test = data_test['images'], data_test['label']

    return X_train, y_train, X_test, y_test


def normalize_images(images, mean=None, std=None):
   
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
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    print(f"Model loaded from {path}")

    return checkpoint
