"""
Neural Network Architecture Definitions

This module contains fully connected neural network architectures
used for the digit classification and embedding tasks.
"""

import torch
import torch.nn as nn


class FullyConnectedNN(nn.Module):
    """
    Fully connected neural network for digit classification.

    This network can be configured with different hidden layer sizes
    and activation functions for hyperparameter tuning.
    """

    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.3, use_batchnorm=True):
        """
        Initialize the fully connected neural network.

        Args:
            input_size (int): Size of input features (e.g., 28*28 for MNIST)
            hidden_sizes (list): List of hidden layer sizes
            output_size (int): Number of output classes
            dropout_rate (float): Dropout probability (default: 0.0)
            use_batchnorm (bool): Whether to use batch normalization (default: True)
        """
        super(FullyConnectedNN, self).__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            # Add BatchNorm after Linear, before activation (following MNIST notebook pattern)
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor

        Returns:
            torch.Tensor: Output logits
        """
        x = x.view(x.size(0), -1)  # Flatten input
        return self.network(x)


class EmbeddingNetwork(nn.Module):
    """
    Fully connected neural network for embedding generation.

    Maps input images to a low-dimensional latent space for
    triplet loss training.
    """

    def __init__(self, input_size, hidden_sizes, embedding_size):
        """
        Initialize the embedding network.

        Args:
            input_size (int): Size of input features
            hidden_sizes (list): List of hidden layer sizes
            embedding_size (int): Dimension of embedding space
        """
        super(EmbeddingNetwork, self).__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, embedding_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass to generate embeddings.

        Args:
            x (torch.Tensor): Input tensor

        Returns:
            torch.Tensor: Embedding vector
        """
        x = x.view(x.size(0), -1)  # Flatten input
        return self.network(x)
