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
    Returns:
      model: Configured neural network model
    """
    # Hyperparameter 1: Number of hidden layers (1-3)
    num_layers = trial.suggest_int('num_layers', 1, 3)

    # Hyperparameter 2: Hidden layer size (128-512)
    hidden_size = trial.suggest_int('hidden_size', 128, 512)

    # Hyperparameter 3: Dropout rate (0.0-0.5)
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.5)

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
    Returns:
        float: Validation accuracy to maximize
    """
    model = build_model_from_trial(trial).to(device) #building model from trial
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True) #

    # Hyperparameter 5: Weight decay (L2 regularization)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    # Hyperparameter 6: Optimizer type (removed SGD - Adam/RMSprop work better)
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'RMSprop'])

    # Create optimizer based on trial selection
    if optimizer_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:  # RMSprop
        optimizer = optim.RMSprop(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }

    for epoch in range(num_epochs):
        # Training epoch - ensure model is in train mode
        model.train()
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
    X_train, y_train, X_test, y_test = load_handwritten_dataset(train_path, test_path)

    # Normalize data
    X_train_norm, mean, std = normalize_images(X_train)
    X_test_norm, _, _ = normalize_images(X_test, mean, std)

    # Create data loaders with seed for reproducibility
    train_loader, val_loader = create_data_loaders(
        X_train_norm, y_train, X_test_norm, y_test,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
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

    X_train, y_train, X_test, y_test = load_handwritten_dataset(train_path, test_path)
    X_train_norm, mean, std = normalize_images(X_train)
    X_test_norm, _, _ = normalize_images(X_test, mean, std)

    train_loader, val_loader = create_data_loaders(
        X_train_norm, y_train, X_test_norm, y_test,
        batch_size=batch_size,
        shuffle=True
    )

    # Get best hyperparameters
    best_params = study.best_trial.params

    # Build model with best hyperparameters
    num_layers = best_params['num_layers']
    hidden_size = best_params['hidden_size']
    dropout_rate = best_params['dropout_rate']
    use_batchnorm = True  # Always enabled (not tuned)
    learning_rate = best_params['learning_rate']
    weight_decay = best_params['weight_decay']
    optimizer_name = best_params['optimizer']

    hidden_sizes = [hidden_size] * num_layers
    model = FullyConnectedNN(
        input_size=784,
        hidden_sizes=hidden_sizes,
        output_size=10,
        dropout_rate=dropout_rate,
        use_batchnorm=use_batchnorm
    ).to(device)

    # Use optimizer from best trial
    if optimizer_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:  # RMSprop
        optimizer = optim.RMSprop(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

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
