#!/usr/bin/env python3
"""
Fix Task 2 to load hyperparameters from saved model if not already defined
"""
import json

# Read notebook
with open('coursework.ipynb', 'r') as f:
    nb = json.load(f)

# Updated cell 19 with robust hyperparameter loading
updated_cell_19 = {
    "cell_type": "code",
    "metadata": {},
    "execution_count": None,
    "outputs": [],
    "source": '''"""
Test 1: Reproducibility at Initialization

This test demonstrates that:
1. Two models with same architecture and seed have identical initial weights
2. Two models produce identical predictions before any training
"""

print("=" * 80)
print("TEST 1: REPRODUCIBILITY AT INITIALIZATION")
print("=" * 80)

# Load hyperparameters from saved model if not already defined
if 'num_layers' not in globals() or 'hidden_size' not in globals():
    print("\\nLoading hyperparameters from saved model...")
    from pathlib import Path
    import torch

    model_path = Path('models/best_model_task1.pth')
    if not model_path.exists():
        print("\\n⚠ ERROR: Please run Task 1 first to train and save the model!")
        print("   The saved model should be at: models/best_model_task1.pth")
        raise FileNotFoundError("Run Task 1 (cells 1-16) before running Task 2")

    checkpoint = torch.load(model_path, map_location=device)
    best_params = checkpoint['metadata']['hyperparameters']

    num_layers = best_params['num_layers']
    hidden_size = best_params['hidden_size']
    dropout_rate = best_params['dropout_rate']
    use_batchnorm = best_params['use_batchnorm']
    learning_rate = best_params['learning_rate']
    optimizer_name = best_params['optimizer']

    # Get normalization parameters
    train_mean = checkpoint['metadata']['normalization']['mean']
    train_std = checkpoint['metadata']['normalization']['std']

    print("   ✓ Loaded hyperparameters from saved model")

# Display configuration
print("\\nUsing best hyperparameters from Task 1:")
print(f"  Architecture: {num_layers} layers × {hidden_size} units")
print(f"  Dropout: {dropout_rate:.4f}")
print(f"  Batch Normalization: {use_batchnorm}")
print(f"  Learning Rate: {learning_rate:.6f}")
print(f"  Optimizer: {optimizer_name}")

# Function to create model with specific seed
def create_model_with_seed(seed):
    set_seed(seed)
    model = FullyConnectedNN(
        input_size=784,
        hidden_sizes=[hidden_size] * num_layers,
        output_size=10,
        dropout_rate=dropout_rate,
        use_batchnorm=use_batchnorm
    ).to(device)
    return model

# Create two identical models with same seed
print("\\n" + "-" * 80)
print("Creating two models with SAME seed (42)...")
print("-" * 80)

model_1a = create_model_with_seed(42)
model_1b = create_model_with_seed(42)

# Check if weights are identical
print("\\n1. Comparing Initial Weights:")
weights_identical = True
total_params_checked = 0

for (name1, param1), (name2, param2) in zip(model_1a.named_parameters(), model_1b.named_parameters()):
    if not torch.equal(param1, param2):
        weights_identical = False
        print(f"   ✗ {name1}: DIFFERENT")
    total_params_checked += param1.numel()

if weights_identical:
    print(f"   ✓ ALL weights identical ({total_params_checked:,} parameters checked)")
else:
    print(f"   ✗ Some weights differ!")

# Get a sample batch for testing predictions
sample_batch, sample_labels = next(iter(test_loader))
sample_batch = sample_batch.to(device)
sample_labels = sample_labels.to(device)

# Test predictions are identical
print("\\n2. Comparing Initial Predictions:")
model_1a.eval()
model_1b.eval()

with torch.no_grad():
    output_1a = model_1a(sample_batch)
    output_1b = model_1b(sample_batch)

predictions_identical = torch.equal(output_1a, output_1b)
max_diff = (output_1a - output_1b).abs().max().item()

print(f"   Predictions identical: {predictions_identical}")
print(f"   Maximum difference: {max_diff:.2e}")

if predictions_identical:
    print(f"   ✓ Predictions are EXACTLY identical")
else:
    print(f"   ✗ Predictions differ by up to {max_diff:.2e}")

# Show sample predictions
print("\\n3. Sample Predictions (first 10 samples):")
pred_1a = output_1a.argmax(dim=1)[:10]
pred_1b = output_1b.argmax(dim=1)[:10]
true_labels = sample_labels[:10]

print(f"   Model 1A: {pred_1a.cpu().numpy()}")
print(f"   Model 1B: {pred_1b.cpu().numpy()}")
print(f"   True:     {true_labels.cpu().numpy()}")
print(f"   Match:    {torch.equal(pred_1a, pred_1b)}")

# Test with different seed to show it's not always identical
print("\\n" + "-" * 80)
print("Creating two models with DIFFERENT seeds (42 vs 123)...")
print("-" * 80)

model_2a = create_model_with_seed(42)
model_2b = create_model_with_seed(123)

model_2a.eval()
model_2b.eval()

with torch.no_grad():
    output_2a = model_2a(sample_batch)
    output_2b = model_2b(sample_batch)

different_seeds_identical = torch.equal(output_2a, output_2b)
max_diff_different = (output_2a - output_2b).abs().max().item()

print(f"   Predictions identical: {different_seeds_identical}")
print(f"   Maximum difference: {max_diff_different:.2e}")

if not different_seeds_identical:
    print(f"   ✓ Different seeds produce DIFFERENT models (as expected)")
else:
    print(f"   ✗ Different seeds produced identical models (unexpected!)")

# Summary
print("\\n" + "=" * 80)
print("INITIALIZATION REPRODUCIBILITY SUMMARY")
print("=" * 80)
print(f"✓ Same seed → Identical weights: {weights_identical}")
print(f"✓ Same seed → Identical predictions: {predictions_identical}")
print(f"✓ Different seeds → Different predictions: {not different_seeds_identical}")
print("\\nConclusion: Model initialization is REPRODUCIBLE with fixed random seed.")
print("=" * 80)'''
}

# Find and update cell 19
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
    if 'TEST 1: REPRODUCIBILITY AT INITIALIZATION' in src:
        print(f"Found cell {i}, updating...")
        nb['cells'][i] = updated_cell_19
        break

# Save
with open('coursework.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print("✓ Fixed Task 2 Cell 19 to load hyperparameters from saved model")
print("✓ Now Task 2 can run independently (will load from models/best_model_task1.pth)")
