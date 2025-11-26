# src/reproducibility_test.py

import torch
import numpy as np
from copy import deepcopy
from torch import optim

from src.models import FullyConnectedNN
from src.training import train_model, set_seed


def build_best_model(best_params, device):
    """
    Rebuild the best architecture from Optuna parameters.
    """
    num_layers = best_params["num_layers"]
    hidden_size = best_params["hidden_size"]
    dropout_rate = best_params["dropout_rate"]
    learning_rate = best_params["learning_rate"]
    optimizer_name = best_params["optimizer"]
    momentum = best_params.get("momentum", 0.0)

    hidden_sizes = [hidden_size] * num_layers

    model = FullyConnectedNN(
        input_size=784,
        hidden_sizes=hidden_sizes,
        output_size=10,
        dropout_rate=dropout_rate,
    ).to(device)

    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    else:
        optimizer = optim.RMSprop(model.parameters(), lr=learning_rate)

    return model, optimizer


def run_reproducibility_test(
    best_params,
    train_loader,
    test_loader,
    device,
    num_epochs: int = 20,
):
    """
    Run two independent trainings from the same seed and check:
      - initial weights equality
      - predictions before training
      - final weights equality
      - predictions after training
    """
    criterion = torch.nn.CrossEntropyLoss()

    # ------------------------------------------------------
    # FIXED BATCH: use the same test batch for both runs
    # ------------------------------------------------------
    sample_batch, sample_labels = next(iter(test_loader))
    sample_batch = sample_batch.to(device)  # shape [B, 28, 28]
    sample_labels = sample_labels.to(device)

    # FullyConnectedNN already flattens in forward(), so no manual view needed.

    # ---------------- RUN 1 ----------------
    print("\n=== RUN 1 ===")
    set_seed(123)

    model1, optimizer1 = build_best_model(best_params, device)
    initial_weights_1 = deepcopy(model1.state_dict())

    # Before training
    model1.eval()
    with torch.no_grad():
        preds_before_1 = model1(sample_batch).argmax(dim=1)

    # Train
    train_model(
        model1,
        train_loader,
        test_loader,
        criterion,
        optimizer1,
        num_epochs,
        device,
        scheduler=None,
    )

    # After training
    model1.eval()
    with torch.no_grad():
        preds_after_1 = model1(sample_batch).argmax(dim=1)

    final_weights_1 = deepcopy(model1.state_dict())

    # ---------------- RUN 2 ----------------
    print("\n=== RUN 2 ===")
    set_seed(123)

    model2, optimizer2 = build_best_model(best_params, device)
    initial_weights_2 = deepcopy(model2.state_dict())

    model2.eval()
    with torch.no_grad():
        preds_before_2 = model2(sample_batch).argmax(dim=1)

    train_model(
        model2,
        train_loader,
        test_loader,
        criterion,
        optimizer2,
        num_epochs,
        device,
        scheduler=None,
    )

    model2.eval()
    with torch.no_grad():
        preds_after_2 = model2(sample_batch).argmax(dim=1)

    final_weights_2 = deepcopy(model2.state_dict())

    # ---------------- CHECKS ----------------
    print("\n=== REPRODUCIBILITY CHECK ===")

    initial_identical = all(
        torch.equal(initial_weights_1[k], initial_weights_2[k])
        for k in initial_weights_1
    )
    final_identical = all(
        torch.equal(final_weights_1[k], final_weights_2[k])
        for k in final_weights_1
    )

    preds_before_equal = torch.equal(preds_before_1, preds_before_2)
    preds_after_equal = torch.equal(preds_after_1, preds_after_2)

    print(f"Initial weights identical?     {initial_identical}")
    print(f"Predictions before identical?  {preds_before_equal}")
    print(f"Final weights identical?       {final_identical}")
    print(f"Predictions after identical?   {preds_after_equal}")

    return {
        "initial_identical": initial_identical,
        "preds_before_equal": preds_before_equal,
        "final_identical": final_identical,
        "preds_after_equal": preds_after_equal,
    }
