"""Optional CUDA implementations for fixed inference layouts."""

from functools import lru_cache
import ctypes as ct
import os
import torch
from ..runtime import ROOT


@lru_cache(None)
def library():
    path = ROOT / "geotransformer/ordered_members.so"
    if not path.is_file() or os.getenv("CERA_DISABLE_ORDERED") == "1":
        return None
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.ordered_members.argtypes = [ptr] * 5 + [ct.c_int, ct.c_int] + [ptr] * 3
    lib.ordered_members.restype = ct.c_int
    lib.sincos256.argtypes = [ptr] * 3 + [ct.c_int, ptr]
    lib.sincos256.restype = ct.c_int
    lib.kpweight15.argtypes = [ptr] * 4 + [ct.c_int] * 3 + [ct.c_float] * 2 + [ptr] * 2
    lib.kpweight15.restype = ct.c_int
    return lib


def select(r, s, ids, order, weights):
    if (
        not ids.is_cuda
        or not 1 <= ids.size(1) <= 64
        or not len(ids)
        or ids.shape != order.shape
        or ids.shape != weights.shape
        or any(a.dtype != torch.long for a in (ids, r, s, order))
        or weights.dtype != torch.float32
        or torch.is_grad_enabled()
        or r.ndim != 1
        or s.shape != r.shape
        or any(a.device != ids.device for a in (r, s, order, weights))
        or os.getenv("CERA_CPU_MEMBERS") == "1"
        or library() is None
    ):
        return None
    with torch.cuda.device(ids.device):
        inputs = [a.contiguous() for a in (r, s, ids, order, weights)]
        keys = ids.new_zeros((len(ids), 16))
        mass = weights.new_zeros((len(ids), 16))
        status = library().ordered_members(
            *(a.data_ptr() for a in inputs),
            *ids.shape,
            keys.data_ptr(),
            mass.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA ordered members failed with status {status}")
        return keys, mass > 0, mass


def sinusoid(x, freq):
    if (
        not x.is_cuda
        or x.device != freq.device
        or not 0 < x.numel() <= 2**23
        or freq.shape != (128,)
        or not freq.is_contiguous()
        or x.dtype != torch.float32
        or freq.dtype != torch.float32
        or not x.is_contiguous()
        or os.getenv("CERA_STANDARD_SINCOS") == "1"
        or library() is None
    ):
        return None
    with torch.cuda.device(x.device):
        y = x.new_empty((*x.shape, 256))
        status = library().sincos256(
            x.data_ptr(),
            freq.data_ptr(),
            y.data_ptr(),
            x.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA sinusoid failed with status {status}")
        return y


@lru_cache(None)
def _layout_ok(device):
    # Check sum order and scalar division for this PyTorch/CUDA combination.
    # Fall back if a future kernel changes the reduction sequence.
    lane = torch.arange(1023, device=device, dtype=torch.float32).view(-1, 3)
    points = torch.sin(lane * 0.071) * 0.02
    sq = points**2
    expected = (sq[:, 0] + sq[:, 2]) + sq[:, 1]
    z = sq.sum(1)
    return torch.equal(z, expected) and torch.equal(1 - z.sqrt() / 0.05, 1 - z.sqrt() * 20)


def influence(q, p, ids, centers, sigma, inf):
    """Match the released KPConv layout. The support padding index is len(p)."""
    if (
        not q.is_cuda
        or q.ndim != 2
        or q.shape[1] != 3
        or p.ndim != 2
        or p.shape[1] != 3
        or centers.shape != (15, 3)
        or ids.ndim != 2
        or len(ids) != len(q)
        or ids.dtype != torch.long
        or not 0 < ids.numel() <= 2**26
        or sigma not in (0.05, 0.1, 0.2, 0.4)
        or torch.is_grad_enabled()
        or any(
            x.device != q.device or x.dtype != torch.float32 or not x.is_contiguous()
            for x in (q, p, centers)
        )
        or os.getenv("CERA_STANDARD_KPCONV") == "1"
        or library() is None
        or not _layout_ok(q.device)
    ):
        return None
    with torch.cuda.device(q.device):
        ids = ids.contiguous()
        z = q.new_empty((*ids.shape, 15))
        status = library().kpweight15(
            q.data_ptr(),
            p.data_ptr(),
            ids.data_ptr(),
            centers.data_ptr(),
            len(q),
            len(p),
            ids.shape[1],
            1.0 / sigma,
            inf,
            z.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA KPConv weights failed with status {status}")
        return z.transpose(1, 2)
