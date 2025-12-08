import torch
from torch.utils.data import Dataset
import numpy as np

class TripletDataset(Dataset):
    """
    PyTorch Dataset for generating triplets (anchor, positive, negative).

    Creates triplets from a labeled dataset for triplet loss training. Each item
    returns an anchor image, a positive image (same class), and a negative image
    (different class).
    """

    def __init__(self, images, labels):
        """
        Initialize TripletDataset.

        Args:
            images (np.ndarray or torch.Tensor): Images array, shape [N, ...]
            labels (np.ndarray or torch.Tensor): Labels array, shape [N]
        """
        self.images = torch.FloatTensor(images)
        self.labels = torch.LongTensor(labels)

        self.label_to_indices = self._build_index_dict()

    def _build_index_dict(self):
        """Maps each label to the indices belonging to that class."""
        label_to_indices = {}
        for idx, label in enumerate(self.labels):
            label = int(label.item())
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        return label_to_indices

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        Get a triplet (anchor, positive, negative) for the given index.

        Args:
            idx (int): Index of the anchor image

        Returns:
            tuple: (anchor, positive, negative) where:
                - anchor: Image at index idx
                - positive: Random image with same label as anchor (different index)
                - negative: Random image with different label than anchor
        """
        anchor = self.images[idx]
        anchor_label = int(self.labels[idx].item())

        # Positive sample (same label, different index)
        pos_idx = np.random.choice(self.label_to_indices[anchor_label])
        while pos_idx == idx:
            pos_idx = np.random.choice(self.label_to_indices[anchor_label])

        positive = self.images[pos_idx]

        # Negative sample (different label)
        neg_label = anchor_label
        while neg_label == anchor_label:
            neg_label = np.random.choice(list(self.label_to_indices.keys()))

        neg_idx = np.random.choice(self.label_to_indices[neg_label])
        negative = self.images[neg_idx]

        return anchor, positive, negative
