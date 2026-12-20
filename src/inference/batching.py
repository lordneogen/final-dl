# Schedule inference batches and reduce their size when memory recovery is required.
"""Adaptive batching utilities (no GPU dependency for unit tests)."""
from __future__ import annotations

import os
from typing import Callable, TypeVar

T = TypeVar("T")
U = TypeVar("U")


def batch_size() -> int:
    return max(1, int(os.environ.get("DL_BATCH_SIZE", "32")))


# Yield batches and recover from eligible memory-pressure errors using smaller batches.
def adaptive_batches(items: list[T], size: int, generate: Callable[[list[T]], list[U]],
                     is_oom: Callable[[Exception], bool],
                     recover: Callable[[int], None]):
    """Yield (input batch, output batch). On OOM reduce all later batches too."""
    i = 0
    size = max(1, size)
    while i < len(items):
        part = items[i:i+size]
        failed = False
        try:
            output = generate(part)
        except Exception as exc:
            if not is_oom(exc) or len(part) == 1:
                raise
            failed = True
        if failed:
            size = max(1, len(part)//2)
            recover(size)
            continue
        if len(output) != len(part):
            raise RuntimeError("Batch output length mismatch")
        yield part, output
        i += len(part)
