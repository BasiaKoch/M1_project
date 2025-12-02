import torch
import torch.nn as nn


class FullyConnectedNN(nn.Module):
    
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.3, use_batchnorm=True):
   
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
        x = x.view(x.size(0), -1)  # Flatten input
        return self.network(x)


class EmbeddingNetwork(nn.Module):
   
    def __init__(self, input_size, hidden_sizes, embedding_size):

        #Initializing the embedding network.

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
        
        x = x.view(x.size(0), -1)  # Flatten input
        return self.network(x)
