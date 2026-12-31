import os
import platform
import subprocess

import numpy as np
import torch
import torchvision

from src.config import save_config
from src.data import load_cifar10, prepare_data, corrupt_labels
from src.model import SmallCNN
from src.weights import snapshot


def setup_run(cfg, device):
    run_dir = cfg["run_dir"]
    os.makedirs(cfg["run_dir"], exist_ok= True)
    cfg["environment"] = get_environment(device)
    
    #Loading and preparing the data
    train_set, test_set = load_cifar10(cfg["data"]["data_root"])
    subset_ind = np.load(cfg["data"]["subset_path"])
    x_train, y_train, x_test, y_test, mean, std = prepare_data(train_set, test_set, subset_ind)    
    
    #Corrupting the labels
    y_true = _to_numpy(y_train)
    y_test_np = _to_numpy(y_test)
    y_noisy, selected = corrupt_labels(y_train, cfg["noise"], cfg["seeds"]["corruption"])
    #COnverting the noisy labels into int64 tensors
    y_noisy = _to_numpy(y_noisy)
    selected = _to_numpy(selected).astype(bool)
    
    #Checks
    check_setup(cfg, train_set, test_set, subset_ind, x_train, y_true, x_test, y_test_np, y_noisy, selected)
    
    #Model and W0: seed immediately after building, build on CPu then we move
    torch.manual_seed(cfg["seeds"]["init"])
    model = SmallCNN(**cfg["model"]).to(device)   
    w0 = snapshot(model)
    
    #Save records
    np.savez(os.path.join(run_dir, "labels.npz"),
             y_true=y_true, y_noisy=y_noisy, selected=selected)
    torch.save({k: v.cpu() for k, v in w0.items()}, os.path.join(run_dir, "w0.pt"))
    save_config(cfg, os.path.join(run_dir, "config.json"))
    
    #Return everything. with data on the device
    return {
        "cfg": cfg,
        "model": model,
        "w0": w0,
        "x_train": x_train.to(device),
        "y_train_noisy": torch.from_numpy(y_noisy).long().to(device),
        "y_train_true": torch.from_numpy(y_true).long().to(device),
        "selected": torch.from_numpy(selected).to(device),
        "x_test": x_test.to(device),
        "y_test": torch.from_numpy(y_test_np).long().to(device),
        "mean": mean, "std": std,
    }
    

#Helper function that collects the git commit hash, whether the working tree has uncommitted changes and the versions for libraries
def get_environment(device):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text = True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text= True).strip())
        
    except Exception:
        commit, dirty = "unknown", None
        
    return {
        "git_commit": commit, "git_dirty": dirty,
        "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    
    

def check_setup(cfg, train_set, test_set, subset_ind,
                x_train, y_true, x_test, y_test, y_noisy, selected):
    """Built-in checks, run at the start of every run. Raises AssertionError on any problem.
    All inputs are on the CPU; labels and mask are NumPy arrays."""
    p = cfg["noise"]
    n = len(subset_ind)

    # 1. shapes
    assert n == 10000, f"subset has {n} indices, expected 10000"
    assert tuple(x_train.shape) == (n, 3, 32, 32), f"x_train shape {tuple(x_train.shape)}"
    assert tuple(x_test.shape) == (10000, 3, 32, 32), f"x_test shape {tuple(x_test.shape)}"
    assert y_true.shape == (n,) and y_noisy.shape == (n,), "train label shapes"
    assert y_test.shape == (10000,), "test label shape"

    # 2. values: no NaN/inf, labels in range, normalisation worked
    assert torch.isfinite(x_train).all() and torch.isfinite(x_test).all(), "NaN/inf in images"
    assert y_noisy.min() >= 0 and y_noisy.max() <= 9, "noisy labels out of range"
    assert x_train.mean(dim=(0, 2, 3)).abs().max() < 1e-3, "train mean not ~0"
    assert (x_train.std(dim=(0, 2, 3)) - 1).abs().max() < 1e-2, "train std not ~1"

    # 3. the subset matches the original dataset (guards against an index mix-up)
    assert np.array_equal(y_true, np.array(train_set.targets)[subset_ind]), \
        "subset labels don't match the original dataset at those indices"
    assert np.array_equal(np.bincount(y_true, minlength=10), np.full(10, n // 10)), \
        "subset is not class-balanced"

    # 4. test labels are untouched
    assert np.array_equal(y_test, np.array(test_set.targets)), "test labels differ from original"

    # 5. corruption behaves as designed
    assert selected.sum() == round(p * n), "wrong number of selected labels"
    changed = y_noisy != y_true
    assert not (changed & ~selected).any(), "a label changed outside the selected set"
    frac = changed.mean()
    assert abs(frac - 0.9 * p) < 0.01, f"changed fraction {frac:.4f}, expected about {0.9 * p:.4f}"

    

def _to_numpy(a):
    """Tensor or array -> NumPy array on the CPU."""
    return a.cpu().numpy() if torch.is_tensor(a) else np.asarray(a)