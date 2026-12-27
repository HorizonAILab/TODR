from pathlib import Path

import numpy as np
from scipy.io import loadmat
from torch.utils.data import Dataset


def normalize(x, mode, reference):
    x = x.astype(np.float64)
    if mode == "hellinger":
        if (x < 0).any():
            raise ValueError("Hellinger normalization requires nonnegative features")
        mass = x.sum(1, keepdims=True)
        x = np.sqrt(x / np.maximum(mass, 1e-12)) * np.sqrt(x.shape[1])
    elif mode == "standard":
        mean, std = reference
        x = (x - mean) / std
    return x.astype(np.float32)


class MultiViewDataset(Dataset):
    def __init__(self, indices, labels, view_mask, known):
        self.indices = indices
        self.view_mask = view_mask
        self.known = known
        self.labels = np.where(known, labels[indices], 0).astype(np.float32)
        self.views = []

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return [v[i] for v in self.views], self.labels[i], self.view_mask[i], self.known[i]


def load_splits(data_path, index_path, normalization="hellinger"):
    data, split = loadmat(Path(data_path)), loadmat(Path(index_path))
    views = data["X"].ravel()
    labels = data["label"]
    n = views[0].shape[0]
    if labels.shape[0] != n:
        labels = labels.T
    if labels.shape[0] != n or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("Invalid label matrix")
    labels = (labels > 0).astype(np.float32)
    parts = {}
    for name in ("train", "val", "test"):
        rows = split[f"{name}_indices"].ravel()
        if (
            not len(rows)
            or not np.equal(rows, rows.astype(np.int64)).all()
            or rows.min() < 0
            or rows.max() >= n
        ):
            raise ValueError(f"Invalid {name} indices")
        rows = rows.astype(np.int64)

        mask = split[f"mask_{name}"].astype(np.float32)
        if (
            mask.shape != (len(rows), len(views))
            or not np.isin(mask, [0, 1]).all()
            or not mask.any(1).all()
        ):
            raise ValueError(f"Invalid view mask for {name}")
        shape = (len(rows), labels.shape[1])
        known = (
            split["label_M"][: len(rows)].astype(np.float32)
            if name == "train"
            else np.ones(shape, np.float32)
        )
        if known.shape != shape or not np.isin(known, [0, 1]).all() or not known.any():
            raise ValueError("Invalid label mask")
        parts[name] = MultiViewDataset(rows, labels, mask, known)
    rows = np.concatenate([part.indices for part in parts.values()])
    if len(np.unique(rows)) != len(rows):
        raise ValueError("Duplicate or overlapping indices")

    train = parts["train"]
    for j, raw in enumerate(views):
        reference = None
        if normalization == "standard":
            x = raw[train.indices[train.view_mask[:, j] > 0]].astype(np.float64)
            mean, std = x.mean(0), x.std(0)
            reference = mean, np.where(std > 1e-8 * np.maximum(1.0, np.abs(mean)), std, 1.0)
        for part in parts.values():
            mask = part.view_mask[:, j] > 0
            x = np.zeros((len(part), raw.shape[1]), np.float32)
            x[mask] = normalize(raw[part.indices[mask]], normalization, reference)
            if not np.isfinite(x).all():
                raise ValueError(f"Invalid features in view {j}")
            part.views.append(x)
    return parts
