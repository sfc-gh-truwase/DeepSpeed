# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Checks that the ranks of a ``dp_group`` are about to save the same tensors (``dp_verify`` of the fast writers). The file
of ranks whose replicas have drifted apart would have the values of one rank in one part and of another in the next.

The ranks compare a digest of each tensor. That of a tensor on the host is its CRC-32. That of a tensor on an accelerator
is computed there, with nothing but the result copied to the host: its bytes as 64-bit words, each added to a multiple of
its position and mixed by the finalizer of splitmix64, are summed modulo 2**64.

What they detect. Both find any difference confined to one word (a flipped bit, a changed element): the CRC finds every
burst of up to 32 bits, and the mixing is a bijection, so that one other word always gives another sum. Any other
difference, such as two swapped values or a tensor of another training step, goes unnoticed with a probability of about
2**-32 per tensor on the host and 2**-64 on an accelerator, if it has nothing to do with the digest. They are made to find
drift, not tampering: it is easy to construct two tensors with the same digest. The two kinds of digest have nothing in
common, so a tensor must be on the same type of device on every rank."""

import functools
import zlib
from concurrent.futures import ThreadPoolExecutor

import torch

from .dp_group import DPGroupError
from .zip_plan import FAST_CRC_MIN_BYTES, _fast_crc, crc32_combine

DEVICE_CHUNK_BYTES = 32 << 20  # a digest on a device takes three times this of its memory
HOST_PIECE_BYTES = 16 << 20  # what a thread checksums at a time


def _int64(n):
    """``n`` modulo 2**64 as a signed integer, which torch needs."""
    return (n + (1 << 63)) % (1 << 64) - (1 << 63)


_POSITION = 0x9e3779b97f4a7c15
_MIX = [(30, _int64(0xbf58476d1ce4e5b9)), (27, _int64(0x94d049bb133111eb)), (31, 1)]


class DeviceDigest:
    """The digest of tensors of at most ``nbytes`` bytes on ``device``."""

    def __init__(self, device, nbytes):
        words = -(-min(nbytes, DEVICE_CHUNK_BYTES) // 8)
        self.positions = torch.arange(words, dtype=torch.int64, device=device).mul_(_int64(_POSITION))
        self.words, self.shifted = torch.empty_like(self.positions), torch.empty_like(self.positions)

    def __call__(self, data):
        """An int64 tensor of no dimensions on the device, for the uint8 tensor ``data``."""
        total = torch.zeros((), dtype=torch.int64, device=data.device)
        for start in range(0, len(data), DEVICE_CHUNK_BYTES):
            chunk = data[start:start + DEVICE_CHUNK_BYTES]
            n = -(-len(chunk) // 8)
            words, shifted = self.words[:n], self.shifted[:n]
            words[-1] = 0  # the bytes may end within it
            words.view(torch.uint8)[:len(chunk)] = chunk  # which may not be aligned to a word
            words.add_(self.positions[:n]).add_(_int64(start // 8 * _POSITION))
            for shift, factor in _MIX:
                torch.bitwise_right_shift(words, shift, out=shifted)
                shifted.bitwise_and_((1 << (64 - shift)) - 1)  # torch shifts copies of the sign in
                words.bitwise_xor_(shifted).mul_(factor)
            total += words.sum()
        return total


def _crc32(fast, data):
    if fast is None or len(data) < FAST_CRC_MIN_BYTES:
        return zlib.crc32(data)
    return fast.crc32(torch.from_numpy(data), 0)


def digests(arrays, num_threads):
    """The digest of each of ``arrays``: uint8 numpy arrays, or uint8 tensors, which are digested on their device."""
    out, on_device, pieces = [0] * len(arrays), {}, []
    for i, data in enumerate(arrays):
        if isinstance(data, torch.Tensor):
            on_device.setdefault(data.device, []).append(i)
        else:
            pieces += [(i, data[start:start + HOST_PIECE_BYTES]) for start in range(0, len(data), HOST_PIECE_BYTES)]
    sums = []  # the devices compute them while this process checksums what is on the host
    for device, indices in on_device.items():
        digest = DeviceDigest(device, max(len(arrays[i]) for i in indices))
        sums.append((indices, torch.stack([digest(arrays[i]) for i in indices])))
    with ThreadPoolExecutor(num_threads) as pool:
        crcs = pool.map(functools.partial(_crc32, _fast_crc()), [piece for _, piece in pieces])
        for (i, piece), crc in zip(pieces, crcs):
            out[i] = crc32_combine(out[i], crc, len(piece))
    for indices, values in sums:
        for i, value in zip(indices, values.tolist()):
            out[i] = value
    return out


def _first_difference(values):
    """The first index at which the lists ``values``, one per rank, are not all the same, or None."""
    return next((i for i, column in enumerate(zip(*values)) if len(set(column)) > 1), None)


def require_same_tensors(dp, plan, path, num_threads):
    """Raises on every rank of ``dp`` if the tensors of their plans of ``path`` have different bytes, naming the first."""
    what = f"comparing the values to save to {path}"
    with dp.step(what) as step:
        step.value = digests([record.memory() for record in plan.records], num_threads)
    i = _first_difference(step.values)
    if i is None:
        return
    differing = [rank for rank, values in zip(dp.ranks, step.values) if values[i] != step.values[0][i]]
    # A storage can have many tensors (ZeRO flattens the parameters into one): which of them differs?
    with dp.step(what) as step:
        views = plan.views(plan.records[i])
        memory = plan.records[i].memory()
        step.value = digests([memory[start:end] for _, start, end in views], num_threads)
    j = _first_difference(step.values)
    name = f"the storage of {views[0][0]}, outside of its tensors," if j is None else views[j][0]
    raise DPGroupError(f"the ranks of dp_group do not have the same values to save to {path}: {name} is different on "
                       f"rank {', '.join(map(str, differing))} than on rank {dp.ranks[0]}")
