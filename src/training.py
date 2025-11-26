"""
Training Utilities

Functions for training neural networks with various configurations.
"""
# src/training.py

import torch
import numpy as np
import random

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds and deterministic flags for full reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Enforce deterministic behaviour in PyTorch
    torch.use_deterministic_algorithms(True)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch.

    Args:
        model (nn.Module): Neural network model
        train_loader (DataLoader): Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on (cpu or cuda)

    Returns:
        tuple: (average training loss, training accuracy)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Calculate training accuracy
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

    avg_loss = total_loss / len(train_loader)
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


def validate(model, val_loader, criterion, device):
    """
    Validate the model.

    Args:
        model (nn.Module): Neural network model
        val_loader (DataLoader): Validation data loader
        criterion: Loss function
        device: Device to evaluate on

    Returns:
        tuple: (average loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    accuracy = 100.0 * correct / total
    avg_loss = total_loss / len(val_loader)

    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, criterion, optimizer,
                num_epochs, device, scheduler=None, save_best_path=None):
    """
    Train the model for multiple epochs with ModelCheckpoint-like functionality.

    Args:
        model (nn.Module): Neural network model
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        num_epochs (int): Number of training epochs
        device: Device to train on
        scheduler: Learning rate scheduler (optional)
        save_best_path (str, optional): Path to save best model (like ModelCheckpoint)

    Returns:
        dict: Training history with losses and accuracies
    """
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': []
    }

    best_val_accuracy = 0.0

    for epoch in range(num_epochs):
        # Train for one epoch (now returns both loss and accuracy)
        train_loss, train_accuracy = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = validate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_accuracy)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)

        if scheduler is not None:
            scheduler.step()

        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Train Acc: {train_accuracy:.2f}%, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val Acc: {val_accuracy:.2f}%")

        # Save best model (like Keras ModelCheckpoint)
        if save_best_path and val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_accuracy,
                'val_loss': val_loss,
            }, save_best_path)
            print(f"  → Best model saved! (Val Acc: {val_accuracy:.2f}%)")

    return history

def evaluate_model(model, data_loader, device):
    """
    Evaluate a trained model on a given DataLoader.

    Returns:
        accuracy (float): accuracy in percent
        all_labels (torch.Tensor): ground-truth labels
        all_preds (torch.Tensor): predicted labels
    """
    model.eval()
    correct = 0
    total = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for data, target in data_loader:
            data = data.to(device)
            target = target.to(device)

            outputs = model(data)
            preds = outputs.argmax(dim=1)

            correct += (preds == target).sum().item()
            total += target.size(0)

            all_labels.append(target.cpu())
            all_preds.append(preds.cpu())

    accuracy = 100.0 * correct / total
    all_labels = torch.cat(all_labels)
    all_preds = torch.cat(all_preds)

    return accuracy, all_labels, all_preds
