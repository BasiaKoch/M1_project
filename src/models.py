import torch
import torch.nn as nn


class FullyConnectedNN(nn.Module):
    """
    Fully connected neural network with configurable architecture.

    A flexible feed-forward neural network with customizable hidden layers,
    batch normalization, dropout regularization, and ReLU activations.
    Designed for classification tasks.
    """

    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.3, use_batchnorm=True):
        """
        Initialize the fully connected neural network.

        Args:
            input_size (int): Dimension of input features
            hidden_sizes (list of int): List of hidden layer sizes (e.g., [256, 128])
            output_size (int): Number of output classes
            dropout_rate (float, optional): Dropout probability for regularization. Default: 0.3
            use_batchnorm (bool, optional): Whether to use batch normalization. Default: True
        """
        super(FullyConnectedNN, self).__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            # Adding BatchNorm after Linear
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
            x (torch.Tensor): Input tensor of any shape with batch dimension first

        Returns:
            torch.Tensor: Output logits, shape (batch_size, output_size)
        """
        x = x.view(x.size(0), -1)  # Flatten input
        return self.network(x)


class EmbeddingNetwork(nn.Module):
    """
    Neural network that maps inputs to a low-dimensional embedding space.

    A fully connected network designed for metric learning tasks (e.g., triplet loss).
    Maps high-dimensional inputs to a lower-dimensional embedding space where
    semantic similarity is preserved as geometric proximity.
    """

    def __init__(self, input_size, hidden_sizes, embedding_size):
        """
        Initialize the embedding network.

        Args:
            input_size (int): Dimension of input features
            hidden_sizes (list of int): List of hidden layer sizes (e.g., [256, 128])
            embedding_size (int): Dimension of output embedding (e.g., 2 for 2D visualization)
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
        Forward pass to compute embeddings.

        Args:
            x (torch.Tensor): Input tensor of any shape with batch dimension first

        Returns:
            torch.Tensor: Embeddings, shape (batch_size, embedding_size)
        """
        x = x.view(x.size(0), -1)  # Flatten input
        return self.network(x)
