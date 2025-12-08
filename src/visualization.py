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


# -----------------------------------




def plot_triplet_diagnostics(d_ap, d_an, individual_losses, alpha=1.0):
    """Visualizes triplet loss diagnostics."""
    
    import numpy as np
    import matplotlib.pyplot as plt

    # Detach tensors for NumPy conversion
    d_ap_np = d_ap.detach().cpu().numpy()
    d_an_np = d_an.detach().cpu().numpy()
    losses_np = individual_losses.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Plot 1: Loss distribution
    axes[0].hist(losses_np, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].axvline(losses_np.mean(), color='green', linestyle='--', linewidth=2)
    axes[0].set_title("Distribution of Individual Triplet Losses")
    axes[0].grid(alpha=0.3)

    # Plot 2: d(a,p) vs d(a,n)
    axes[1].scatter(d_ap_np, d_an_np, alpha=0.5, s=15, c='steelblue')
    max_val = max(d_ap_np.max(), d_an_np.max())
    x_line = np.linspace(0, max_val, 100)
    y_line = x_line + alpha
    axes[1].plot(x_line, y_line, 'r--', linewidth=2)
    axes[1].set_xlabel("d(a,p)")
    axes[1].set_ylabel("d(a,n)")
    axes[1].set_title("Triplet Distances")
    axes[1].grid(alpha=0.3)
    axes[1].set_aspect('equal')

    # Plot 3: Histogram of d(a,p) vs d(a,n)
    axes[2].hist(d_ap_np, bins=30, alpha=0.6, label="d(a,p)", color='green')
    axes[2].hist(d_an_np, bins=30, alpha=0.6, label="d(a,n)", color='red')
    axes[2].axvline(d_ap_np.mean(), color='green', linestyle='--', linewidth=2)
    axes[2].axvline(d_an_np.mean(), color='red', linestyle='--', linewidth=2)
    axes[2].set_title("Distance Distributions")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("\nSummary Statistics:")
    print(f"  Mean d(a,p): {d_ap_np.mean():.4f}")
    print(f"  Mean d(a,n): {d_an_np.mean():.4f}")
    print(f"  Mean loss  : {losses_np.mean():.4f}")
    print(f"  Margin α   : {alpha}")



