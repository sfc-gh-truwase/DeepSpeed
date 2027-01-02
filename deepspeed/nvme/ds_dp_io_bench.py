# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Saves and loads of replicated state by the ranks of one node, with and without the ``dp_group`` of the fast writers and
readers:

- save: the first rank writes the whole file (``one``), or every rank writes a part of it (``dp``), after a comparison of the
  values of the tensors across the ranks with ``--verify_values`` (``dp-verify``, the ``dp_verify`` of the writers);
- load: every rank reads the whole file (``all``), or 1/N of it and gets the rest from the others (``dp``), to the
  accelerator and to the host. On the host the ranks read into shared memory: ``dp`` copies the state from there to memory
  of each rank, and ``dp-shared`` (``dp_host_shared``) maps it, copy-on-write, before the load returns. ``dp`` and
  ``dp-shared`` read the parts that the ranks saved, and ``all`` the file of one writer; ``all-parts`` and ``dp-one`` read
  the other of the two. With ``--readers``, the first ranks alone also load the parts (``dp``, with fewer ``ranks``).

With ``--vanilla``, the first rank also saves and loads a file alone with ``torch.save`` and ``torch.load``, or ``save_file``
and ``load_file`` of ``safetensors`` (``vanilla``). To compare one rank with one rank, run it with ``--nproc_per_node=1``.

On a node with 8 GPUs, from the root of the repository, with a directory on the local NVMe drives (a RAID-0 of them,
to use more than one):

    PYTHONPATH=. torchrun --standalone --nproc_per_node=8 deepspeed/nvme/ds_dp_io_bench.py --dir /local_nvme/bench \\
        --size_gib 32 --phases --verify --json dp_io.json

It needs ``size_gib`` of free memory per GPU twice over (the state and what is loaded), and per rank on the host for the
loads to it, and once more for the shared memory of ``dp``. The drives need room for two files.
On the CPU, add ``--device cpu --size_gib 1``.

The time of a run is that of the slowest rank, from a barrier. A save includes the fsync. Every configuration keeps its
handles and buffers from run to run, and its first run, which allocates them, is not counted. Not every read is O_DIRECT,
so the page cache of the files is dropped before every load. GiB/s is the size of the file, or of its parts together, over
the time, for loads too, where ``all`` reads N times that from the drives (fewer if the page cache serves some ranks).

``--phases`` also prints where the time of ``dp`` and ``dp-shared`` loads to the host goes, each phase on its slowest rank
(so they add up to more than the time of the load): ``allocate`` the shared memory, ``read`` this rank's part, ``wait`` for
the other ranks' reads, ``copy`` or ``map`` the bytes, ``free`` the shared memory. ``touch`` is not in the time of the load:
it is what the first access to every page of the loaded state takes after it, which should be no page faults.

``vanilla`` always prints what its time leaves out: the ``fsync`` after a save, which these functions do not do, and the
``touch`` after a load to the host, which is where ``safetensors`` reads the file: its ``load_file`` only maps it."""

import argparse
import functools
import glob
import json
import os
import statistics
import time

import torch
import torch.distributed as dist

from deepspeed.io import FastSafeReader, FastSafeWriter, FastTorchReader, FastTorchWriter
from deepspeed.io.parts import LogicalFile

GIB = 1 << 30
WRITERS = {"torch": FastTorchWriter, "safe": FastSafeWriter}
READERS = {"torch": FastTorchReader, "safe": FastSafeReader}


class Vanilla:
    """The functions of ``torch`` or ``safetensors``, called as the fast writers and readers are."""

    def __init__(self, face):
        if face == "torch":
            self.save = torch.save
            self.load = functools.partial(torch.load, weights_only=False)
        else:
            from safetensors.torch import load_file, save_file  # nothing else here needs the package
            self.save, self.load = save_file, load_file

    def close(self):
        pass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, help="where to write, on the drives to measure")
    parser.add_argument("--size_gib", type=float, default=32)
    parser.add_argument("--runs", type=int, default=3, help="counted runs, after one that is not")
    parser.add_argument("--formats", nargs="+", choices=list(WRITERS), default=list(WRITERS))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="where the saved state is")
    parser.add_argument("--dest", nargs="+", choices=["cuda", "cpu"], help="where to load; default: device and cpu")
    parser.add_argument("--par", type=int, default=4, help="intra-op parallelism of the DeepNVMe handles")
    parser.add_argument("--window_mib", type=int, default=512, help="pinned memory of each writer and reader")
    parser.add_argument("--chunk_mib", type=int, default=32, help="what a rank reads between two exchanges")
    parser.add_argument("--copy_threads", type=int, help="threads of a rank for the copy of dp loads to the host")
    parser.add_argument("--readers", type=int, nargs="+", default=[], help="also load the parts with this many ranks")
    parser.add_argument("--phases", action="store_true", help="print the phases of dp loads to the host")
    parser.add_argument("--verify", action="store_true", help="compare the files, and what is loaded with the state")
    parser.add_argument("--verify_values", action="store_true", help="also time saves with dp_verify")
    parser.add_argument("--vanilla", action="store_true", help="also time torch and safetensors without DeepNVMe")
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args()
    args.dest = args.dest or list(dict.fromkeys([args.device, "cpu"]))
    if args.device == "cpu" and "cuda" in args.dest:
        parser.error("--dest cuda needs --device cuda")
    return args


def make_state(nbytes, device):
    """bfloat16 tensors of the shapes of a decoder layer of width 4096 (small ones among large ones), the same on every
    rank."""
    shapes = [(4096, 4096)] * 4 + [(11008, 4096)] * 3 + [(4096, )] * 2
    state, left, i = {}, int(nbytes), 0
    while left >= 2:
        shape = shapes[i % len(shapes)]
        if 2 * torch.Size(shape).numel() > left:
            shape = (left // 2, )
        t = torch.empty(shape, dtype=torch.bfloat16, device=device)
        t.view(-1).view(torch.uint8).random_(0, 256, generator=torch.Generator(device).manual_seed(i))
        dist.broadcast(t, 0)
        state[f"layers.{i // len(shapes)}.{i % len(shapes)}.weight"] = t
        left -= 2 * t.numel()
        i += 1
    return state


def timed(call, device):
    """Seconds of ``call`` on the slowest rank, and its result here."""
    dist.barrier()
    start = time.perf_counter()
    result = call()
    seconds = torch.tensor([time.perf_counter() - start], dtype=torch.float64, device=device)
    dist.all_reduce(seconds, dist.ReduceOp.MAX)
    return seconds.item(), result


def drop_cache(path):
    for file, _ in LogicalFile(path).files:
        fd = os.open(file, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def remove(path):
    """Removes the file ``path`` and its parts."""
    for name in glob.glob(glob.escape(path) + "*"):
        os.unlink(name)


def same_files(a, b):
    """Whether two files hold the same bytes, each in parts or not."""
    a, b, piece = LogicalFile(a), LogicalFile(b), 64 << 20
    with a.opened() as read_a, b.opened() as read_b:
        return a.size == b.size and all(
            read_a(at, min(piece, a.size - at)) == read_b(at, min(piece, a.size - at))
            for at in range(0, a.size, piece))


def touch(state):
    """Reads one byte of every page."""
    for t in state.values():
        bytes_of(t)[::4096].max()


def check(ok, what, device):
    """Raises on every rank if ``ok`` is False on any."""
    flag = torch.tensor([int(ok)], device=device)
    dist.all_reduce(flag, dist.ReduceOp.MIN)
    if not flag.item():
        raise RuntimeError(f"verification failed: {what}")


def bytes_of(t):
    return t.reshape(-1).view(torch.uint8)


def main():
    args = parse_args()
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, ranks, group = dist.get_rank(), dist.get_world_size(), dist.group.WORLD
    device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    if rank == 0:
        os.makedirs(args.dir, exist_ok=True)
    dist.barrier()
    state = make_state(args.size_gib * GIB, device)
    fewer = {n: dist.new_group(list(range(n))) for n in args.readers}
    handle = dict(par=args.par, window_bytes=args.window_mib << 20)
    results = []

    def slowest(phases):
        """The median over the counted runs of each phase, on its slowest rank."""
        values = torch.tensor([list(p.values()) for p in phases[1:]], dtype=torch.float64, device=device)
        dist.all_reduce(values, dist.ReduceOp.MAX)
        return {name: statistics.median(column) for name, column in zip(phases[0], values.t().tolist())}

    def report(kind, face, how, dest, seconds, nbytes, phases=None, ranks=ranks):
        median = statistics.median(seconds[1:])
        results.append(
            dict(op=kind,
                 format=face,
                 how=how,
                 dest=dest,
                 ranks=ranks,
                 bytes=nbytes,
                 first_run_s=seconds[0],
                 runs_s=seconds[1:],
                 median_s=median,
                 gib_per_s=nbytes / GIB / median,
                 phases_s=phases))
        if rank == 0:
            print(
                f"{kind:4} {face:5} {how:9} {dest or '-':4} {ranks:3} ranks  median {median:8.3f} s  {nbytes / GIB / median:8.2f} GiB/s"
                f"  (runs {', '.join(f'{s:.3f}' for s in seconds[1:])}; first {seconds[0]:.3f})",
                flush=True)
            if phases:
                print("     phases: " + ", ".join(f"{name} {s:.3f}" for name, s in phases.items()), flush=True)

    if rank == 0:
        print(f"{ranks} ranks, {args.size_gib} GiB in {len(state)} tensors on {args.device}, {args.dir}", flush=True)
    for face in args.formats:
        paths = {how: os.path.join(args.dir, f"dp_io_bench.{how}.{face}") for how in ("one", "dp")}
        if args.verify_values:
            paths["dp-verify"] = paths["dp"]
        if args.vanilla:
            paths["vanilla"] = os.path.join(args.dir, f"dp_io_bench.vanilla.{face}")
        try:
            for how, path in paths.items():
                vanilla = how == "vanilla"
                writes = how not in ("one", "vanilla") or rank == 0
                writer = Vanilla(face) if vanilla else WRITERS[face](
                    dp_group=None if how == "one" else group, dp_verify=how == "dp-verify", **handle)
                save = functools.partial(writer.save, state, path) if writes else lambda: None
                seconds, phases = [], []
                for _ in range(args.runs + 1):
                    if rank == 0:
                        remove(path)  # not timed: freeing the blocks of the old files takes long
                    seconds.append(timed(save, device)[0])
                    if vanilla:
                        sync = functools.partial(fsync, path) if writes else lambda: None
                        phases.append({"fsync": timed(sync, device)[0]})
                writer.close()
                nbytes = LogicalFile(path).size
                report("save", face, how, None, seconds, nbytes,
                       slowest(phases) if phases else None, 1 if vanilla else ranks)
            if args.verify:
                check(rank != 0 or same_files(paths["one"], paths["dp"]), f"{face}: the files differ", device)
            for dest in args.dest:
                loads = [("all", "one", None, ranks), ("all-parts", "dp", None, ranks),
                         ("dp-one", "one", group, ranks), ("dp", "dp", group, ranks)]
                if dest == "cpu":
                    loads.append(("dp-shared", "dp", group, ranks))
                loads += [("dp", "dp", few, n) for n, few in fewer.items()]
                if args.vanilla:
                    loads.append(("vanilla", "vanilla", None, 1))
                for how, source, readers, n in loads:
                    path, reads = paths[source], rank < n
                    vanilla = how == "vanilla"
                    reader = Vanilla(face) if vanilla else READERS[face](dp_group=readers if reads else None,
                                                                         dp_chunk_bytes=args.chunk_mib << 20,
                                                                         dp_host_shared=how == "dp-shared",
                                                                         dp_copy_threads=args.copy_threads,
                                                                         **handle)
                    target = str(device) if dest == "cuda" else "cpu"
                    load = functools.partial(reader.load, path, target) if reads else lambda: None
                    seconds, phases = [], []
                    for _ in range(args.runs + 1):
                        loaded = None  # freed before the next load is timed
                        if rank == 0:  # not all reads are O_DIRECT: start every load from the drives
                            drop_cache(path)
                        second, loaded = timed(load, device)
                        seconds.append(second)
                        if args.phases and dest == "cpu" and readers is group:
                            start = time.perf_counter()
                            touch(loaded)
                            phases.append({**reader._reader.dp_phases, "touch": time.perf_counter() - start})
                        if vanilla and dest == "cpu":
                            # not a partial of loaded: it would keep the file mapped, and so cached, into the next run
                            first_access = (lambda: touch(loaded)) if reads else lambda: None
                            phases.append({"touch": timed(first_access, device)[0]})
                    if args.verify:
                        ok = not reads or loaded.keys() == state.keys() and all(
                            torch.equal(bytes_of(t.to(device)), bytes_of(state[name])) for name, t in loaded.items())
                        check(ok, f"{face}: a load to {dest} ({how}, {n} ranks) differs from the state", device)
                    reader.close()
                    report("load", face, how, dest, seconds, nbytes, slowest(phases) if phases else None, n)
        finally:
            if rank == 0:
                for path in paths.values():
                    remove(path)
    if rank == 0:
        for op, base in (("save", "one"), ("load", "all")):
            for r in results:
                if r["op"] == op and r["how"] not in (base, "vanilla"):
                    other = next(
                        b for b in results
                        if b["op"] == op and b["how"] == base and (b["format"], b["dest"]) == (r["format"], r["dest"]))
                    print(
                        f"{op} {r['format']:5} {r['dest'] or '-':4}: {r['how']} ({r['ranks']} ranks) is {other['median_s'] / r['median_s']:.2f}x "
                        f"as fast as {base}")
        if args.verify_values:
            saves = {(r["format"], r["how"]): r["median_s"] for r in results if r["op"] == "save"}
            for face in args.formats:
                off, on = saves[face, "dp"], saves[face, "dp-verify"]
                print(f"save {face:5}: dp_verify adds {on - off:.3f} s ({(on / off - 1) * 100:+.0f}%) to {off:.3f} s")
        if args.verify:
            print("verified: the files are identical, and every load gives the saved state")
        if args.json:
            with open(args.json, "w") as f:
                json.dump(dict(args=vars(args), results=results), f, indent=1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
