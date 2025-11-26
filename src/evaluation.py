"""
Evaluation and Metrics

Functions for evaluating model performance and computing metrics.
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(model, data_loader, device):
    """
    Evaluate model on a dataset.

    Args:
        model (nn.Module): Neural network model
        data_loader (DataLoader): Data loader for evaluation
        device: Device to evaluate on

    Returns:
        tuple: (accuracy, predictions, true_labels)
    """
    model.eval()
    predictions = []
    true_labels = []

    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)

            predictions.extend(predicted.cpu().numpy())
            true_labels.extend(target.cpu().numpy())

    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    accuracy = 100.0 * (predictions == true_labels).sum() / len(true_labels)

    return accuracy, predictions, true_labels


def get_embeddings(model, data_loader, device):
    """
    Extract embeddings from the model.

    Args:
        model (nn.Module): Embedding network
        data_loader (DataLoader): Data loader
        device: Device to use

    Returns:
        tuple: (embeddings, labels) as numpy arrays
    """
    model.eval()
    embeddings = []
    labels = []

    with torch.no_grad():
        for data, target in data_loader:
            data = data.to(device)
            embedding = model(data)

            embeddings.append(embedding.cpu().numpy())
            labels.append(target.numpy())

    embeddings = np.vstack(embeddings)
    labels = np.concatenate(labels)

    return embeddings, labels


def compute_confusion_matrix(predictions, true_labels, class_names=None):
    """
    Compute and return confusion matrix.

    Args:
        predictions (array): Model predictions
        true_labels (array): Ground truth labels
        class_names (list): Optional class names

    Returns:
        numpy.ndarray: Confusion matrix
    """
    cm = confusion_matrix(true_labels, predictions)
    return cm


def print_classification_report(predictions, true_labels, class_names=None):
    """
    Print classification report with precision, recall, and F1-score.

    Args:
        predictions (array): Model predictions
        true_labels (array): Ground truth labels
        class_names (list): Optional class names
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]

    report = classification_report(true_labels, predictions,
                                   target_names=class_names)
    print(report)
    return report
