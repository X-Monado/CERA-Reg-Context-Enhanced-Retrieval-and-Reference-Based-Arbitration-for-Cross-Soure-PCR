"""Intra-pair geometry for the two directed 3DCSR encoder calls."""

import os
import torch


class PairGeometry:
    """Scoped to one raw batch and its exact reverse_graph permutation.

    Each cloud keeps its original point order under the permutation. Patch
    indices are local to that cloud. Only the two coordinate-based embedding
    tensors and patch tuples are eligible, never features or attention scores.
    """

    def __init__(self):
        self.patches = self.pos = None
        self.limit = max(0, int(os.getenv("CERA_GEOMETRY_CACHE_MIB", "4096"))) << 20

    def partition(self, fn, ref, ref_nodes, src, src_nodes, limit):
        if self.patches is not None:
            right, left = self.patches
            self.patches = None
            return left, right
        self.patches = (fn(ref, ref_nodes, limit), fn(src, src_nodes, limit))
        return self.patches

    def embed(self, embedding, ref, src):
        if self.pos is not None:
            right, left = self.pos
            self.pos = None
            return left, right
        result = embedding(ref), embedding(src)
        size = sum(t.numel() * t.element_size() for t in result)
        # Do not pin a large geometry while candidates are processed on a busy GPU.
        if size <= self.limit and (
            size < (256 << 20)
            or not ref.is_cuda
            or torch.cuda.mem_get_info(ref.device)[0] >= (6144 << 20)
        ):
            self.pos = result
        return result
