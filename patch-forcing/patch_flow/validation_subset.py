"""Deterministic class-balanced validation selection, without image decoding."""

import random
import hashlib
import json
from pathlib import Path
from collections import defaultdict


def training_dataset_manifest(samples, classes, root):
    """Hash the complete ordered ImageFolder inventory without decoding images."""
    digest = hashlib.sha256()
    for path, label in samples:
        record = [str(Path(path).relative_to(root)), int(label)]
        digest.update((json.dumps(record, separators=(",", ":")) + "\n").encode())
    return dict(samples=len(samples), classes=classes, inventory_sha256=digest.hexdigest(),
                scope="relative paths and labels in the read-only ImageNet training overlay")


def balanced_validation_indices(targets, samples_per_class=1, seed=2025):
    if not isinstance(samples_per_class, int) or samples_per_class < 1:
        raise ValueError("samples_per_class must be a positive integer")
    groups = defaultdict(list)
    for index, label in enumerate(targets):
        groups[int(label)].append(index)
    if not groups:
        raise ValueError("Validation dataset is empty")
    rng = random.Random(seed)
    for label, indices in sorted(groups.items()):
        if len(indices) < samples_per_class:
            raise ValueError(f"Class {label} has fewer than {samples_per_class} validation images")
        rng.shuffle(indices)
    selected = []
    # Each complete round covers every class; prefixes remain balanced too.
    for offset in range(samples_per_class):
        labels = sorted(groups)
        rng.shuffle(labels)
        selected.extend(groups[label][offset] for label in labels)
    return selected
