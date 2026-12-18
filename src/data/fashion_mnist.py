# File: mccl/src/mccl/data/fashion_mnist.py
"""Reproducible Fashion-MNIST data module for class-incremental learning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


FASHION_MNIST_CLASSES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


@dataclass(frozen=True)
class IncrementalTask:
    index: int
    classes: tuple[int, ...]

    @property
    def name(self) -> str:
        return f"task_{self.index + 1}"


def make_class_order(seed: int = 42,
                     class_order: Optional[Sequence[int]] = None) -> tuple[int, ...]:
    if class_order is not None:
        order = tuple(int(c) for c in class_order)
        if len(order) != 10 or set(order) != set(range(10)):
            raise ValueError("class_order doit être une permutation de 0 à 9.")
        return order
    generator = torch.Generator().manual_seed(seed)
    return tuple(torch.randperm(10, generator=generator).tolist())


def make_incremental_tasks(class_order: Sequence[int],
                           classes_per_task: int = 2) -> tuple[IncrementalTask, ...]:
    order = tuple(int(c) for c in class_order)
    if len(order) != 10 or set(order) != set(range(10)):
        raise ValueError("class_order doit contenir chaque classe de 0 à 9.")
    if classes_per_task < 1 or 10 % classes_per_task:
        raise ValueError("classes_per_task doit être un diviseur positif de 10.")
    return tuple(
        IncrementalTask(i, order[start:start + classes_per_task])
        for i, start in enumerate(range(0, 10, classes_per_task))
    )


def stratified_train_val_indices(targets: torch.Tensor, val_ratio: float = 0.1,
                                 seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio doit être compris entre 0 et 1.")
    targets = torch.as_tensor(targets, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    train_parts, val_parts = [], []

    for class_id in torch.unique(targets, sorted=True).tolist():
        indices = torch.where(targets == class_id)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        n_val = max(1, int(round(len(indices) * val_ratio)))
        if n_val >= len(indices):
            raise ValueError(f"Pas assez d'exemples pour la classe {class_id}.")
        val_parts.append(indices[:n_val])
        train_parts.append(indices[n_val:])

    train_idx, val_idx = torch.cat(train_parts), torch.cat(val_parts)
    train_idx = train_idx[torch.randperm(len(train_idx), generator=generator)]
    val_idx = val_idx[torch.randperm(len(val_idx), generator=generator)]
    return train_idx, val_idx


class FashionMNISTDataModule:
    """Class-incremental Fashion-MNIST; labels remain global in [0, 9]."""

    def __init__(self, root="data/fashion_mnist", batch_size=128,
                 classes_per_task=2, val_ratio=0.1, seed=42,
                 class_order=None, num_workers=0, pin_memory=None,
                 download=True):
        if batch_size < 1 or num_workers < 0:
            raise ValueError("batch_size doit être positif et num_workers >= 0.")
        self.root = Path(root)
        self.batch_size = int(batch_size)
        self.classes_per_task = int(classes_per_task)
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)
        self.num_workers = int(num_workers)
        self.pin_memory = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self.download = bool(download)
        self.class_order = make_class_order(seed, class_order)
        self.tasks = make_incremental_tasks(self.class_order, self.classes_per_task)
        self.train_dataset = self.test_dataset = None
        self.train_indices = self.val_indices = None
        self._ready = False

    def setup(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        self.train_dataset = datasets.FashionMNIST(
            str(self.root), train=True, transform=transform, download=self.download)
        self.test_dataset = datasets.FashionMNIST(
            str(self.root), train=False, transform=transform, download=self.download)
        self.train_indices, self.val_indices = stratified_train_val_indices(
            self.train_dataset.targets, self.val_ratio, self.seed)
        self._ready = True
        return self

    def _check(self):
        if not self._ready:
            raise RuntimeError("Appelle setup() avant de demander un DataLoader.")

    @staticmethod
    def _filter_indices(targets, base_indices, classes):
        class_ids = torch.tensor(tuple(classes), dtype=torch.long)
        return base_indices[torch.isin(targets[base_indices], class_ids)]

    def _loader(self, dataset, indices, shuffle=False, seed_offset=0):
        generator = torch.Generator().manual_seed(self.seed + seed_offset)
        return DataLoader(
            Subset(dataset, indices.tolist()),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
            generator=generator if shuffle else None,
            persistent_workers=self.num_workers > 0,
        )

    def train_loader(self, task_index):
        self._check()
        task = self.tasks[task_index]
        targets = torch.as_tensor(self.train_dataset.targets, dtype=torch.long)
        idx = self._filter_indices(targets, self.train_indices, task.classes)
        return self._loader(self.train_dataset, idx, True, 1000 + task_index)

    def task_validation_loader(self, task_index):
        self._check()
        task = self.tasks[task_index]
        targets = torch.as_tensor(self.train_dataset.targets, dtype=torch.long)
        idx = self._filter_indices(targets, self.val_indices, task.classes)
        return self._loader(self.train_dataset, idx)

    def seen_validation_loader(self, task_index):
        self._check()
        if not 0 <= task_index < len(self.tasks):
            raise IndexError("task_index hors limites.")
        seen = tuple(c for t in self.tasks[:task_index + 1] for c in t.classes)
        targets = torch.as_tensor(self.train_dataset.targets, dtype=torch.long)
        idx = self._filter_indices(targets, self.val_indices, seen)
        return self._loader(self.train_dataset, idx)

    def seen_test_loader(self, task_index):
        self._check()
        if not 0 <= task_index < len(self.tasks):
            raise IndexError("task_index hors limites.")
        seen = tuple(c for t in self.tasks[:task_index + 1] for c in t.classes)
        targets = torch.as_tensor(self.test_dataset.targets, dtype=torch.long)
        idx = self._filter_indices(targets, torch.arange(len(targets)), seen)
        return self._loader(self.test_dataset, idx)

    def all_test_loader(self):
        self._check()
        return self._loader(self.test_dataset, torch.arange(len(self.test_dataset)))

    def task_summary(self):
        return [{
            "task_index": t.index,
            "task_name": t.name,
            "class_ids": list(t.classes),
            "class_names": [FASHION_MNIST_CLASSES[c] for c in t.classes],
        } for t in self.tasks]
