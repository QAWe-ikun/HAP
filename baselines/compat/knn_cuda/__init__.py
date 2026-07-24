"""Small API-compatible fallback for the unavailable KNN_CUDA 0.2 wheel.

AnyPlace imports :class:`KNN` unconditionally, although its released inference
path uses ``torch_cluster`` FPS rather than this class.  This implementation
keeps the import valid and provides the same batched KNN interface via PyTorch
if another code path instantiates it.
"""

from __future__ import annotations

import torch


class KNN:
    def __init__(self, k: int = 1, transpose_mode: bool = False) -> None:
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self.transpose_mode = transpose_mode

    def __call__(
        self, reference: torch.Tensor, query: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.transpose_mode:
            reference = reference.transpose(1, 2)
            query = query.transpose(1, 2)
        if reference.ndim != 3 or query.ndim != 3:
            raise ValueError("KNN expects batched rank-3 tensors")
        if reference.shape[0] != query.shape[0] or reference.shape[2] != query.shape[2]:
            raise ValueError("Reference and query batch/feature dimensions must match")
        if self.k > reference.shape[1]:
            raise ValueError("k cannot exceed the number of reference points")

        distances = torch.cdist(query, reference, p=2)
        distances, indices = torch.topk(
            distances, self.k, dim=-1, largest=False, sorted=True
        )
        if not self.transpose_mode:
            distances = distances.transpose(1, 2).contiguous()
            indices = indices.transpose(1, 2).contiguous()
        return distances, indices
