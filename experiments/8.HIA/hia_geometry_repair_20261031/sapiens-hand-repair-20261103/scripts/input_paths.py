"""Explicit dataset relocation with content verification; never fix upstream paths."""
import hashlib
from pathlib import Path

ORIGINAL_ROOT=Path('/data/shangguanrz/pic-edit-datasets')


def frozen_input(path,expected_sha256,dataset_root):
    path=Path(path)
    if path.is_relative_to(ORIGINAL_ROOT):
        path=Path(dataset_root)/path.relative_to(ORIGINAL_ROOT)
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected_sha256:
        raise ValueError(f'Frozen input content changed: {path}')
    return path
