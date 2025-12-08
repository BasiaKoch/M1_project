import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    Triplet loss for metric learning.

    The loss function encourages the network to learn embeddings where samples
    of the same class are closer than samples from different classes.

    The loss is computed as:
        l(a,p,n) = max(0, d(a,p) - d(a,n) + alpha)

    where d is the Euclidean distance, a is anchor, p is positive (same class),
    and n is negative (different class).

    Args:
        alpha (float): Margin value for the triplet loss. Default: 1.0
    """
    def __init__(self, alpha=1.0):
        """
        Initialize TripletLoss.

        Args:
            alpha (float): Margin value for the triplet loss. Default: 1.0
        """
        super().__init__()
        self.alpha = alpha

    def forward(self, anchor, positive, negative):
        """
        Compute triplet loss for a batch of embeddings.

        Args:
            anchor (torch.Tensor): Anchor embeddings, shape (batch_size, embedding_dim)
            positive (torch.Tensor): Positive embeddings (same class as anchor), shape (batch_size, embedding_dim)
            negative (torch.Tensor): Negative embeddings (different class), shape (batch_size, embedding_dim)

        Returns:
            torch.Tensor: Scalar tensor containing the mean triplet loss over the batch
        """
        # Compute Euclidean distances
        d_ap = F.pairwise_distance(anchor, positive)
        d_an = F.pairwise_distance(anchor, negative)

        # Compute triplet loss: max(0, d(a,p) - d(a,n) + alpha)
        losses = torch.relu(d_ap - d_an + self.alpha)

        # Average the loss over the batch for optimization
        return losses.mean() 
 