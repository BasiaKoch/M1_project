"""
Hyperparameter Tuning with Optuna

This script performs automated hyperparameter tuning for the fully connected
neural network using Optuna. It optimizes 5 key hyperparameters to find the
best configuration for the digit classification task.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import optuna
import numpy as np
from pathlib import Path

from src.models import FullyConnectedNN
from src.utils import load_handwritten_dataset, normalize_images, create_data_loaders
from src.training import set_seed, train_model, validate


def build_model_from_trial(trial, input_size=784, output_size=10):
    """
    Build a model based on trial hyperparameters.

    Simplified based on MNIST1 lecture notebook which achieved 97.88% with:
    - 2 layers of 200 units each
    - ReLU activation
    - Adam optimizer

    Args:
        trial: Optuna trial object
        input_size: Size of flattened input (default: 784 for 28x28 images)
        output_size: Number of output classes (default: 10 for digits)

    Returns:
        model: Configured neural network model
    """
    # Hyperparameter 1: Number of hidden layers (1-2)
    # Lecture MNIST1: 2 layers worked best (97.88%)
    num_layers = trial.suggest_int('num_layers', 1, 2)

    # Hyperparameter 2: Hidden layer size (128-256)
    # Lecture MNIST1: 200 units achieved 97.88%, focus around that
    hidden_size = trial.suggest_int('hidden_size', 128, 256)

    # Hyperparameter 3: Dropout rate (0.0-0.3)
    # Keep it simple like lectures - they didn't use dropout and got 97%
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.3)

    # Batch Normalization: ALWAYS ENABLED (not tuned)
    # Helps stabilize training and improve convergence
    use_batchnorm = True

    # Create hidden sizes list based on number of layers
    hidden_sizes = [hidden_size] * num_layers

    # Build the model with BatchNorm option
    model = FullyConnectedNN(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
        dropout_rate=dropout_rate,
        use_batchnorm=use_batchnorm
    )

    return model


def objective(trial, train_loader, val_loader, device, num_epochs=10, verbose=False):
    """
    Optuna objective function to optimize.

    Args:
        trial: Optuna trial object
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        device: Device to train on (cpu or cuda)
        num_epochs: Number of epochs to train (default: 10)
        verbose: Whether to print training progress (default: False)

    Returns:
        float: Validation accuracy to maximize
    """
    # Build model with trial hyperparameters
    model = build_model_from_trial(trial).to(device)

    # Hyperparameter 4: Learning rate
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-3, log=True)

    # Hyperparameter 5: Optimizer type
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'SGD', 'RMSprop'])

    # Create optimizer based on trial selection
    if optimizer_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_name == 'SGD':
        momentum = trial.suggest_float('momentum', 0.0, 0.95)
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    else:  # RMSprop
        optimizer = optim.RMSprop(model.parameters(), lr=learning_rate)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Train the model with custom loop to avoid printing
    model.train()
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }

    for epoch in range(num_epochs):
        # Training epoch
        total_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        # Validation
        from src.training import validate
        val_loss, val_accuracy = validate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)

        if verbose:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val Acc: {val_accuracy:.2f}%")

    # Return best validation accuracy
    best_val_accuracy = max(history['val_accuracy'])

    return best_val_accuracy


def run_hyperparameter_tuning(n_trials=20, num_epochs=10, batch_size=128):
    """
    Run hyperparameter tuning using Optuna.

    Args:
        n_trials: Number of trials to run (default: 20)
        num_epochs: Number of epochs per trial (default: 10)
        batch_size: Batch size for training (default: 128)

    Returns:
        study: Optuna study object with results
    """
    # Set random seed for reproducibility
    set_seed(42)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    data_dir = Path(__file__).parent / 'data'
    train_path = data_dir / 'handwritten-dataset-bk489-train.npz'
    test_path = data_dir / 'handwritten-dataset-bk489-test.npz'

    print("Loading dataset...")
    Xtr, ytr, Xtest, ytest = load_handwritten_dataset(train_path, test_path)

    # Normalize data
    Xtr_norm, mean, std = normalize_images(Xtr)
    Xtest_norm, _, _ = normalize_images(Xtest, mean, std)

    # Create data loaders with seed for reproducibility
    train_loader, val_loader = create_data_loaders(
        Xtr_norm, ytr, Xtest_norm, ytest,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )

    print(f"Training samples: {len(Xtr)}")
    print(f"Test samples: {len(Xtest)}")
    print(f"\nStarting hyperparameter tuning with {n_trials} trials...")
    print("=" * 80)

    # Create Optuna study
    study = optuna.create_study(
        direction='maximize',  # Maximize validation accuracy
        study_name='fcnn_hyperparameter_tuning'
    )

    # Optimize
    study.optimize(
        lambda trial: objective(trial, train_loader, val_loader, device, num_epochs, verbose=False),
        n_trials=n_trials,
        show_progress_bar=True
    )

    # Print results
    print("\n" + "=" * 80)
    print("Hyperparameter Tuning Complete!")
    print("=" * 80)
    print(f"\nBest trial: #{study.best_trial.number}")
    print(f"Best validation accuracy: {study.best_trial.value:.4f}%")
    print("\nBest hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")

    return study


def save_best_model(study, device, batch_size=128):
    """
    Train and save the best model found by hyperparameter tuning.

    Args:
        study: Optuna study object with results
        device: Device to train on
        batch_size: Batch size for training
    """
    print("\n" + "=" * 80)
    print("Training final model with best hyperparameters...")
    print("=" * 80)

    # Load dataset again
    data_dir = Path(__file__).parent / 'data'
    train_path = data_dir / 'handwritten-dataset-bk489-train.npz'
    test_path = data_dir / 'handwritten-dataset-bk489-test.npz'

    Xtr, ytr, Xtest, ytest = load_handwritten_dataset(train_path, test_path)
    Xtr_norm, mean, std = normalize_images(Xtr)
    Xtest_norm, _, _ = normalize_images(Xtest, mean, std)

    train_loader, val_loader = create_data_loaders(
        Xtr_norm, ytr, Xtest_norm, ytest,
        batch_size=batch_size,
        shuffle=True
    )

    # Get best hyperparameters
    best_params = study.best_trial.params

    # Build model with best hyperparameters
    num_layers = best_params['num_layers']
    hidden_size = best_params['hidden_size']
    dropout_rate = best_params['dropout_rate']
    use_batchnorm = best_params['use_batchnorm']
    learning_rate = best_params['learning_rate']

    hidden_sizes = [hidden_size] * num_layers
    model = FullyConnectedNN(
        input_size=784,
        hidden_sizes=hidden_sizes,
        output_size=10,
        dropout_rate=dropout_rate,
        use_batchnorm=use_batchnorm
    ).to(device)

    # Always use Adam optimizer (best from lectures)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    criterion = nn.CrossEntropyLoss()

    # Train for more epochs for final model
    print("\nTraining final model for 30 epochs...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=30,
        device=device,
        scheduler=None
    )

    # Save the model
    save_path = Path(__file__).parent / 'models' / 'best_tuned_model.pth'
    save_path.parent.mkdir(exist_ok=True)

    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparameters': best_params,
        'history': history,
        'normalization': {'mean': mean, 'std': std}
    }, save_path)

    print(f"\nBest model saved to: {save_path}")
    print(f"Final validation accuracy: {max(history['val_accuracy']):.2f}%")


if __name__ == '__main__':
    # Run hyperparameter tuning
    study = run_hyperparameter_tuning(n_trials=20, num_epochs=10, batch_size=128)

    # Save the best model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_best_model(study, device, batch_size=128)

    # Optionally, save the study results
    study_path = Path(__file__).parent / 'models' / 'optuna_study.pkl'
    study_path.parent.mkdir(exist_ok=True)

    import pickle
    with open(study_path, 'wb') as f:
        pickle.dump(study, f)

    print(f"\nStudy results saved to: {study_path}")
