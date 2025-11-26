"""
Custom Loss Functions

This module implements the triplet loss function for metric learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    Triplet Loss implementation for metric learning.

    The loss function encourages the network to learn embeddings where
    samples of the same class are closer than samples from different classes.

    Loss formula:
    L = (1/|T|) * sum_{(a,p,n) in T} max(0, d(f(xa), f(xp)) - d(f(xa), f(xn)) + alpha)

    where:
    - (a, p, n) is a triplet: anchor, positive (same class), negative (different class)
    - d is the Euclidean distance
    - f is the embedding function (neural network)
    - alpha is the margin
    """

    def __init__(self, margin=1.0):
        """
        Initialize triplet loss.

        Args:
            margin (float): Margin value (alpha) for the triplet loss
        """
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        """
        Compute triplet loss.

        Args:
            anchor (torch.Tensor): Anchor embeddings (batch_size, embedding_dim)
            positive (torch.Tensor): Positive embeddings (batch_size, embedding_dim)
            negative (torch.Tensor): Negative embeddings (batch_size, embedding_dim)

        Returns:
            torch.Tensor: Scalar loss value
        """
        # Compute Euclidean distances
        pos_distance = F.pairwise_distance(anchor, positive, p=2)
        neg_distance = F.pairwise_distance(anchor, negative, p=2)

        # Compute triplet loss
        losses = F.relu(pos_distance - neg_distance + self.margin)

        return losses.mean()


def create_triplets(embeddings, labels, num_triplets=None):
    """
    Create triplets for triplet loss training.

    Args:
        embeddings (torch.Tensor): Input embeddings or images
        labels (torch.Tensor): Corresponding labels
        num_triplets (int, optional): Number of triplets to generate

    Returns:
        tuple: (anchors, positives, negatives) tensors
    """
    # Implementation for generating triplets
    # This is a placeholder - full implementation depends on strategy
    pass

# src/losses.py
# src/losses.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class TripletLoss(nn.Module):
    """
    Implements triplet loss:

    l(a,p,n) = max(0, d(a,p) - d(a,n) + alpha)

    where d is the Euclidean distance.
    """

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, anchor, positive, negative):
        """
        anchor, positive, negative: [batch_size, embedding_dim]
        """
        # d(a,p)
        d_ap = F.pairwise_distance(anchor, positive)

        # d(a,n)
        d_an = F.pairwise_distance(anchor, negative)

        # max(0, d(a,p) - d(a,n) + alpha)
        losses = torch.relu(d_ap - d_an + self.alpha)

        return losses.mean()
