"""
Custom Loss Functions

This module implements the triplet loss function for metric learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    The loss function encourages the network to learn embeddings where
    samples of the same class are closer than samples from different classes.
    """

    def __init__(self, alpha=1.0):
        """
        Initialize triplet loss.

        Args:
            alpha (float): Margin value for the triplet loss
        """
        super().__init__()
        self.alpha = alpha

    def forward(self, anchor, positive, negative):
        """
        Compute triplet loss.

        Args:
            anchor (torch.Tensor): Anchor embeddings (batch_size, embedding_dim)
            positive (torch.Tensor): Positive embeddings (batch_size, embedding_dim)
            negative (torch.Tensor): Negative embeddings (batch_size, embedding_dim)
        """
        # Compute Euclidean distances
        d_ap = F.pairwise_distance(anchor, positive)
        d_an = F.pairwise_distance(anchor, negative)

        # Compute triplet loss: max(0, d(a,p) - d(a,n) + alpha)
        losses = torch.relu(d_ap - d_an + self.alpha)

        return losses.mean() #i average the loss over the batch so that i can use it directly in optimization it is the quantity that i want to minimize 
