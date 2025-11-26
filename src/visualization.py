"""
Visualization Utilities

Functions for creating plots and visualizations.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_training_history(history, save_path=None):
    """
    Plot training and validation metrics over epochs.

    Args:
        history (dict): Dictionary containing training history
        save_path (str, optional): Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Plot loss
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Plot accuracy (both train and val if available)
    if 'train_accuracy' in history:
        axes[1].plot(history['train_accuracy'], label='Train Accuracy', alpha=0.7)
    axes[1].plot(history['val_accuracy'], label='Val Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_confusion_matrix(cm, class_names=None, save_path=None):
    """
    Plot confusion matrix as a heatmap.

    Args:
        cm (numpy.ndarray): Confusion matrix
        class_names (list, optional): Class names for labels
        save_path (str, optional): Path to save the figure
    """
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_embeddings_2d(embeddings, labels, title="2D Embeddings", save_path=None):
    """
    Plot 2D embeddings colored by class labels.

    Args:
        embeddings (numpy.ndarray): 2D embeddings (N x 2)
        labels (numpy.ndarray): Class labels (N,)
        title (str): Plot title
        save_path (str, optional): Path to save the figure
    """
    plt.figure(figsize=(10, 8))

    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for label, color in zip(unique_labels, colors):
        mask = labels == label
        plt.scatter(embeddings[mask, 0], embeddings[mask, 1],
                   c=[color], label=f'Class {label}', alpha=0.6, s=20)

    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_sample_images(images, labels, predictions=None, n_samples=10, save_path=None):
    """
    Plot sample images with their labels and predictions.

    Args:
        images (numpy.ndarray): Array of images
        labels (numpy.ndarray): True labels
        predictions (numpy.ndarray, optional): Predicted labels
        n_samples (int): Number of samples to plot
        save_path (str, optional): Path to save the figure
    """
    n_samples = min(n_samples, len(images))
    fig, axes = plt.subplots(1, n_samples, figsize=(n_samples * 1.5, 2))

    if n_samples == 1:
        axes = [axes]

    for idx in range(n_samples):
        axes[idx].imshow(images[idx], cmap='gray')
        axes[idx].axis('off')

        if predictions is not None:
            title = f'T: {labels[idx]}\nP: {predictions[idx]}'
            color = 'green' if labels[idx] == predictions[idx] else 'red'
            axes[idx].set_title(title, fontsize=10, color=color)
        else:
            axes[idx].set_title(f'Label: {labels[idx]}', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
