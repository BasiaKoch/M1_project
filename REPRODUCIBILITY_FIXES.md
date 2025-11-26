# Critical Reproducibility Issues Fixed

This document outlines the crucial reasoning mistakes that were causing reproducibility failures in the fully connected neural network implementation.

## Issues Identified and Fixed

### 1. **Incomplete `set_seed()` Function** ⚠️ CRITICAL

**Problem:**
The `set_seed()` function in `src/training.py` was missing critical seed settings:
- Missing `random.seed()` - Python's random module is used by DataLoader for shuffling
- Missing `torch.use_deterministic_algorithms(True)` - Required for full PyTorch determinism

**Impact:**
- Non-deterministic behavior even with the same seed
- Different results across runs despite setting seeds
- Inconsistent model initialization and training

**Fix:**
Updated `set_seed()` to include:
```python
import random

def set_seed(seed=42):
    random.seed(seed)  # Python random (used by DataLoader)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)  # CRITICAL
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

---

### 2. **DataLoader Shuffling Without Seeded Generator** ⚠️ CRITICAL

**Problem:**
When creating DataLoaders with `shuffle=True`, PyTorch uses a random number generator that was NOT seeded. This means:
- Each run would shuffle data differently
- Training batches would be in different orders
- Even with the same model weights, training would diverge

**Impact:**
- Different batch order → different gradients → different training trajectories
- Complete loss of reproducibility despite setting seeds

**Fix:**
1. Updated `create_data_loaders()` to accept a `generator` parameter
2. Updated notebook to create a seeded generator:
```python
generator = torch.Generator().manual_seed(42)
train_loader, test_loader = create_data_loaders(
    ..., shuffle=True, generator=generator
)
```

---

### 3. **Inconsistent `set_seed()` Implementations** ⚠️ MODERATE

**Problem:**
Two different `set_seed()` functions existed:
- `src/training.py` - Missing `random.seed()` and `torch.use_deterministic_algorithms()`
- `src/reproducibility_test.py` - Had `torch.use_deterministic_algorithms()` but was duplicate code

**Impact:**
- Confusion about which function to use
- Inconsistent behavior depending on which import was used
- Maintenance burden

**Fix:**
- Consolidated to use the improved `set_seed()` from `src/training.py`
- Updated `reproducibility_test.py` to import from `src.training`

---

## Why These Issues Cause Reproducibility Failures

### Issue 1: Missing `random.seed()`
- DataLoader's shuffling uses Python's `random` module
- Without seeding it, shuffling is non-deterministic
- **Result:** Different data order → different training

### Issue 2: Missing DataLoader Generator
- Even with `random.seed()`, PyTorch DataLoader has its own generator
- Must explicitly pass a seeded `torch.Generator` to DataLoader
- **Result:** Different batch order → different gradients → different weights

### Issue 3: Missing `torch.use_deterministic_algorithms()`
- Some PyTorch operations have non-deterministic implementations
- This flag forces deterministic algorithms (with warnings if unavailable)
- **Result:** Slight numerical differences accumulate → different final weights

---

## Verification

After these fixes, the reproducibility tests should pass:
1. ✅ Same seed → Identical initial weights
2. ✅ Same seed → Identical predictions before training
3. ✅ Same seed → Identical training loss at each epoch
4. ✅ Same seed → Identical validation accuracy at each epoch
5. ✅ Same seed → Identical final weights after training

---

## Files Modified

1. **`src/training.py`**
   - Added `import random`
   - Enhanced `set_seed()` with all necessary seed settings

2. **`src/utils.py`**
   - Updated `create_data_loaders()` to accept `generator` parameter
   - Added documentation about reproducibility requirement

3. **`src/reproducibility_test.py`**
   - Removed duplicate `set_seed()` function
   - Now imports from `src.training`

4. **`coursework.ipynb` (Cell 8)**
   - Added seeded generator creation
   - Updated `create_data_loaders()` call to use generator

---

## Best Practices for Reproducibility

1. **Always set ALL random seeds:**
   - `random.seed()` - Python random
   - `np.random.seed()` - NumPy
   - `torch.manual_seed()` - PyTorch CPU
   - `torch.cuda.manual_seed_all()` - PyTorch GPU

2. **Enable deterministic algorithms:**
   - `torch.use_deterministic_algorithms(True)`

3. **Use seeded generators for DataLoaders:**
   ```python
   generator = torch.Generator().manual_seed(seed)
   loader = DataLoader(..., shuffle=True, generator=generator)
   ```

4. **Set cuDNN to deterministic mode:**
   - `torch.backends.cudnn.deterministic = True`
   - `torch.backends.cudnn.benchmark = False`

5. **Call `model.eval()` during validation/testing:**
   - Ensures BatchNorm and Dropout behave deterministically

---

## Testing Reproducibility

Run the reproducibility test in the notebook (Cell 21) to verify:
- Two training runs with the same seed produce identical results
- All metrics match exactly (within floating-point precision)
- Final model weights are identical

If tests still fail, check:
- Are you using the updated `set_seed()` function?
- Are DataLoaders created with a seeded generator?
- Is `torch.use_deterministic_algorithms(True)` set?
- Are you using `num_workers=0` in DataLoader? (Multi-worker can cause issues)


