# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The process group that ``FastFileWriter`` and ``FastFileReader`` spread the I/O of one file over (FastPersist's data
parallel optimization): the ranks of a data parallel group hold the same state, so each does 1/N of the I/O.

Failures: a rank that fails must not leave the others waiting in a collective that it never joins. All work is therefore
done in *steps* (``DPGroup.step``), which every rank enters and leaves together. A step that fails on any rank raises on
every rank, so that all of them leave the operation at the same point and the group stays usable. What a step cannot
handle is a rank that dies: the others raise, or wait, as the backend does (gloo raises when the connection closes, NCCL
after the timeout of the process group)."""

import bisect
import contextlib

import torch
import torch.distributed as dist

from deepspeed.accelerator import get_accelerator

from .dp_host import node_id


class DPGroupError(RuntimeError):
    """The operation failed on another rank of the group, or its ranks do not agree on what to read or write."""


class _Step:

    def __init__(self, dp, what):
        self.dp, self.what = dp, what
        self.value = None  # what this rank tells the others
        self.values = None  # what every rank told, in group order, after the step

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        report = (None, self.value) if error is None else (f"{type(error).__name__}: {error}", None)
        try:
            reports = self.dp._gather(report)
        except Exception:
            if error is not None:  # the error of this rank says more than that of the collective
                return False
            raise
        if error is not None:
            return False
        failed = [f"rank {rank}: {e}" for rank, (e, _) in zip(self.dp.ranks, reports) if e is not None]
        if failed:
            raise DPGroupError(f"{self.what} failed on {'; '.join(failed)}")
        self.values = [value for _, value in reports]
        return False


class DPGroup:
    """A ``torch.distributed`` process group. ``DPGroup.of(group)`` is None for no group and for a group of one."""

    def __init__(self, group):
        self.group = group
        self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)
        self.ranks = dist.get_process_group_ranks(group)
        self.broken = False  # a collective raised: the ranks are no longer in step, and no other may be called

    @classmethod
    def of(cls, group):
        if group is None:
            return None
        if dist.get_rank(group) < 0:
            raise ValueError("this process is not in dp_group")
        return cls(group) if dist.get_world_size(group) > 1 else None

    def step(self, what):
        """A context manager for one part of the operation, to be entered by every rank. If its body raises on any
        rank, it raises on every rank: the rank's own error where there is one, else ``DPGroupError``. Otherwise
        ``step.values`` is what each rank assigned to ``step.value``."""
        return _Step(self, what)

    def _gather(self, value):
        out = [None] * self.size
        try:
            dist.all_gather_object(out, value, group=self.group)
        except BaseException:
            self.broken = True
            raise
        return out

    def all_gather(self, recv, send):
        try:
            dist.all_gather_into_tensor(recv, send, group=self.group)
        except BaseException:
            self.broken = True
            raise

    def exchange_device(self):
        """Where tensors must be for the fastest all-gather: the accelerator if the group has a backend for it other
        than gloo (which would copy them through the host), else the host."""
        backends = dist.BackendConfig(dist.get_backend_config(self.group)).get_device_backend_map()
        name = get_accelerator().device_name()
        if name != "cpu" and backends.get(name, "gloo") != "gloo":
            return torch.device(get_accelerator().current_device_name())
        return torch.device("cpu")


def node_group(group):
    """The ranks of ``group`` that are on the node of this rank: ``group`` itself if no rank's group is on two nodes, else
    a new group. Every rank of the job must call it at the same point, each with its own group: for a new group PyTorch
    may split the NCCL communicator of all ranks, which waits for those that do not make one."""
    nodes, split = [None] * dist.get_world_size(), [None] * dist.get_world_size()
    dist.all_gather_object(nodes, node_id())
    members = dist.get_process_group_ranks(group)
    ranks = [rank for rank in members if nodes[rank] == node_id()]
    dist.all_gather_object(split, len(ranks) < len(members))
    return dist.new_group(ranks, use_local_synchronization=True) if any(split) else group


def step(dp, what):
    """``dp.step(what)``, or a context manager that does nothing without a group."""
    return contextlib.nullcontext() if dp is None else dp.step(what)


def require_same(values, what):
    """Raises on every rank if the ranks (whose ``values`` every rank has, from a step) do not agree."""
    if any(value != values[0] for value in values):
        raise DPGroupError(f"the ranks of dp_group do not have the same {what}")


def shares(nbytes, size, unit):
    """``[start, end)`` of ``nbytes`` bytes for each of ``size`` ranks: contiguous, of equal size to within ``unit``, and
    starting on multiples of ``unit``."""
    bounds = [nbytes * rank // size // unit * unit for rank in range(size)] + [nbytes]
    return list(zip(bounds, bounds[1:]))


class DPExchange:
    """Fills storages on every rank with the bytes of a file of which each rank reads 1/N.

    The bytes of ``items`` (``[(file offset, nbytes, storage)]``), one after the other, are cut in rounds of N chunks of
    at most ``chunk`` bytes. In each round rank r reads chunk r into ``send`` (``own`` lists the parts of the file it
    is made of), and ``run`` all-gathers the chunks into ``recv`` and copies them to the storages. The number of
    collectives depends on the number of bytes, not of tensors, and the staging memory is ``(N + 1) * chunk`` bytes
    on the device of the collective. It is for storages on an accelerator: those on the host do not need the bytes to be
    sent (see ``dp_host``). The last round is cut in N equal chunks, so that a small file is shared out too."""

    def __init__(self, dp, items, chunk):
        self.dp, self.items = dp, []
        self.starts, self.total = [], 0
        for offset, nbytes, storage in items:
            view = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage, 0, (nbytes, ))
            self.items.append((offset, nbytes, view))
            self.starts.append(self.total)
            self.total += nbytes
        self.rounds, start = [], 0
        while start < self.total:
            size = min(chunk, -(-(self.total - start) // dp.size))
            self.rounds.append((start, size))
            start += size * dp.size
        self.done = 0
        self.devices = {view.device for _, _, view in self.items}
        self.device = dp.exchange_device()
        largest = max((size for _, size in self.rounds), default=0)
        self.send = torch.empty(largest, dtype=torch.uint8, device=self.device)
        self.recv = torch.empty(largest * dp.size, dtype=torch.uint8, device=self.device)

    def signature(self):
        """What must be the same on every rank for the collectives to match and the bytes to be the right ones."""
        return self.device.type, self.rounds, [(offset, nbytes) for offset, nbytes, _ in self.items]

    def _parts(self, start, end):
        """``(index of the item, start in the item, nbytes, position)`` of the bytes ``[start, end)`` of the items."""
        i = max(0, bisect.bisect_right(self.starts, start) - 1)
        while i < len(self.items) and self.starts[i] < end:
            a, b = max(start, self.starts[i]), min(end, self.starts[i] + self.items[i][1])
            if a < b:
                yield i, a - self.starts[i], b - a, a - start
            i += 1

    def own(self, k):
        """``[(file offset, nbytes, send, offset in send)]``: what this rank reads for round ``k``."""
        start, size = self.rounds[k]
        start += size * self.dp.rank
        return [(self.items[i][0] + a, n, self.send, at)
                for i, a, n, at in self._parts(start, min(self.total, start + size))]

    def run(self):
        """The next round, whose chunk is in ``send`` (or being copied there on the current stream)."""
        start, size = self.rounds[self.done]
        self.done += 1
        self.dp.all_gather(self.recv[:size * self.dp.size], self.send[:size])
        end = min(self.total, start + size * self.dp.size)
        for i, a, n, at in self._parts(start, end):
            dst = self.items[i][2]
            dst[a:a + n].copy_(self.recv[at:at + n],
                               non_blocking=self.device.type != "cpu" and dst.device.type != "cpu")

    def drain(self):
        """After a failure on this rank: joins the collectives of the remaining rounds, which the other ranks are in or
        about to enter, with whatever ``send`` holds. The step around them then fails on every rank."""
        while self.done < len(self.rounds) and not self.dp.broken:
            size = self.rounds[self.done][1]
            self.done += 1
            self.dp.all_gather(self.recv[:size * self.dp.size], self.send[:size])

    def synchronize(self):
        for device in self.devices | {self.device}:
            if device.type != "cpu":
                get_accelerator().current_stream(device.index).synchronize()
