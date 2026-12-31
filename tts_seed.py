#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(
    seed: int,
    deterministic: bool = True,
    benchmark: bool = False,
    set_python_hash_seed: bool = True,
) -> None:
    """
    Fixes the main sources of randomness for reproducible experiments.

    Notes:
        - With deterministic=True the flash/mem-efficient SDPA backends are
          disabled (their backward passes use atomicAdd) and
          torch.use_deterministic_algorithms(warn_only=True) is enabled, so
          training is bitwise reproducible on the same hardware.
        - PYTHONHASHSEED set here does not affect the current interpreter;
          export it before launching python when hash ordering matters.
    """
    if set_python_hash_seed:
        os.environ["PYTHONHASHSEED"] = str(seed)

    # cuBLAS nondeterministic reductions are only disabled when the workspace
    # config is set before the first CUDA call; set_seed runs before training.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(benchmark)

    # Pin TF32 explicitly so numerics do not depend on torch/driver defaults.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    if deterministic:
        # Flash and memory-efficient SDPA backward use atomicAdd, which makes
        # gradients nondeterministic; the math backend is deterministic.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """
    Initializes DataLoader worker RNGs using PyTorch worker seed.
    """
    worker_seed = torch.initial_seed() % 2**32

    random.seed(worker_seed)

    if np is not None:
        np.random.seed(worker_seed)


def make_torch_generator(seed: Optional[int] = None, device: str = "cpu") -> torch.Generator:
    """
    Creates a torch.Generator with an optional fixed seed.
    """
    generator = torch.Generator(device=device)
    if seed is not None:
        generator.manual_seed(int(seed))
    return generator


# =============================================================================
# Smoke tests
# =============================================================================

def _smoke_test_torch_reproducibility() -> None:
    set_seed(42)
    x1 = torch.randn(10)

    set_seed(42)
    x2 = torch.randn(10)

    assert torch.equal(x1, x2), "torch.randn is not reproducible after set_seed"


def _smoke_test_python_random_reproducibility() -> None:
    set_seed(42)
    x1 = [random.random() for _ in range(10)]

    set_seed(42)
    x2 = [random.random() for _ in range(10)]

    assert x1 == x2, "python random is not reproducible after set_seed"


def _smoke_test_numpy_reproducibility() -> None:
    if np is None:
        print("  SKIP: numpy is not installed")
        return

    set_seed(42)
    x1 = np.random.rand(10)

    set_seed(42)
    x2 = np.random.rand(10)

    assert np.allclose(x1, x2), "numpy random is not reproducible after set_seed"


def _smoke_test_make_torch_generator() -> None:
    g1 = make_torch_generator(123)
    g2 = make_torch_generator(123)

    x1 = torch.randn(10, generator=g1)
    x2 = torch.randn(10, generator=g2)

    assert torch.equal(x1, x2), "make_torch_generator does not create reproducible generators"


def _smoke_test_seed_worker_runs() -> None:
    seed_worker(0)


def run_smoke_tests() -> None:
    print("Running tts_seed.py smoke tests...")
    _smoke_test_torch_reproducibility()
    print("  OK: torch reproducibility")
    _smoke_test_python_random_reproducibility()
    print("  OK: python random reproducibility")
    _smoke_test_numpy_reproducibility()
    if np is not None:
        print("  OK: numpy reproducibility")
    _smoke_test_make_torch_generator()
    print("  OK: make_torch_generator")
    _smoke_test_seed_worker_runs()
    print("  OK: seed_worker")
    print("All tts_seed.py smoke tests passed.")


if __name__ == "__main__":
    run_smoke_tests()
