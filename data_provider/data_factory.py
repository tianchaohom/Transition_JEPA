import os
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from data_provider.data_loader import MSLSegLoader, PSMSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader
LOADERS = {'PSM': PSMSegLoader, 'MSL': MSLSegLoader, 'SMAP': SMAPSegLoader, 'SMD': SMDSegLoader, 'SWaT': SWATSegLoader}

def load_arrays(dataset, root_path, window):
    loader_cls = LOADERS[dataset]
    loader = loader_cls(SimpleNamespace(), os.path.join(root_path, dataset), window, 1, 'train')
    labels = np.asarray(loader.test_labels).reshape(len(loader.test), -1).max(axis=1)
    return (np.asarray(loader.train, dtype=np.float32), np.asarray(loader.test, dtype=np.float32), labels.astype(np.float32))

def ensure_patch_cache(dataset, root_path, cache_dir, window=100, horizon=100, patch_len=20):
    os.makedirs(cache_dir, exist_ok=True)
    train_path = os.path.join(cache_dir, f'{dataset}_train.npz')
    test_path = os.path.join(cache_dir, f'{dataset}_test.npz')
    if os.path.exists(train_path) and os.path.exists(test_path):
        return (train_path, test_path)
    train, test, labels = load_arrays(dataset, root_path, window)
    train_patches = [train[start:start + window].reshape(window // patch_len, patch_len, -1) for start in range(0, len(train) - window + 1, window)]
    train_patches = np.asarray(train_patches, dtype=np.float32)
    test_patches = []
    target_labels = []
    for start in range(0, len(test) - window - horizon + 1, window):
        current = test[start:start + window]
        future = test[start + window:start + window + horizon]
        test_patches.append(current.reshape(window // patch_len, patch_len, -1))
        target_labels.append(labels[start + window:start + window + horizon].reshape(horizon // patch_len, patch_len).any(axis=1).astype(np.int64))
    np.savez_compressed(train_path, x_patches=np.asarray(train_patches, dtype=np.float32))
    np.savez_compressed(test_path, x_patches=np.asarray(test_patches, dtype=np.float32), y_label=np.asarray(target_labels))
    return (train_path, test_path)

def pretrain_loaders(train_npz_path, batch_size, num_workers=0):
    xp = np.load(train_npz_path)['x_patches'].astype(np.float32)
    n = len(xp)
    split = int(n * 0.9)
    train_ds = TensorDataset(torch.from_numpy(xp[:-1][:split]), torch.from_numpy(xp[1:][:split]))
    val_ds = TensorDataset(torch.from_numpy(xp[:-1][split:]), torch.from_numpy(xp[1:][split:]))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return (train_loader, val_loader)
