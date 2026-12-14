"""Reshard a verl FSDP1 checkpoint (SHARDED_STATE_DICT, DTensor Shard(0) on a 1-D mesh) to a
new world size, so a run saved on 8 GPUs can resume on 4. Writes
{model,optim,extra_state}_world_size_<to>_rank_<r>.pt next to the existing files; nothing is
overwritten or deleted.

    python resume/reshard_fsdp.py <global_step_N/actor> --to 4

Each DTensor is rebuilt as cat(local shards in rank order) -> torch.chunk(to) (the split
DTensor Shard(0) uses), with its mesh rewritten to ranks 0..to-1. Non-DTensor values (Adam
step counts, param_groups) must agree across ranks and are copied. extra_state (LR scheduler,
RNG) is copied from source rank r % from.
"""
import argparse
import copy
import dataclasses
import json
import os
import shutil
import time

import torch
from torch.distributed.tensor import DTensor, Shard


def load(path):
    return torch.load(path, mmap=True, weights_only=False, map_location="cpu")


def make_meshes(old, n):
    if old.mesh.ndim != 1:
        raise SystemExit(f"only 1-D FSDP meshes are supported, got shape {tuple(old.mesh.shape)}")
    meshes = []
    for r in range(n):
        m = copy.copy(old)
        m.mesh = torch.arange(n, dtype=torch.int)
        m._flatten_mesh_list = tuple(range(n))
        m._coordinate_on_dim = [r]
        m._hash = None
        meshes.append(m)
    return meshes


def reshard(srcs, n, meshes, path="", stats=None):
    """srcs: the same object from every source rank -> list of n objects for the new ranks."""
    x = srcs[0]
    if isinstance(x, DTensor):
        if tuple(x.placements) != (Shard(0),):
            raise SystemExit(f"{path}: unsupported placements {x.placements}")
        full = torch.cat([s._local_tensor for s in srcs], 0)
        if full.shape != x.shape:
            raise SystemExit(f"{path}: shards cat to {tuple(full.shape)}, expected {tuple(x.shape)}")
        chunks = list(torch.chunk(full, n, 0))
        chunks += [full.new_empty((0, *full.shape[1:]))] * (n - len(chunks))
        if meshes[0] is None:
            meshes[:] = make_meshes(x.device_mesh, n)
        out = []
        for r, c in enumerate(chunks):  # clone: torch.save would otherwise store all of `full`
            spec = dataclasses.replace(x._spec, mesh=meshes[r])
            out.append(DTensor(c.clone(), spec, requires_grad=False))
        if stats is not None:
            stats["dtensors"] += 1
            stats["numel"] += full.numel()
        return out
    if isinstance(x, dict):
        per_key = {k: reshard([s[k] for s in srcs], n, meshes, f"{path}.{k}", stats) for k in x}
        return [type(x)((k, v[r]) for k, v in per_key.items()) for r in range(n)]
    if isinstance(x, (list, tuple)):
        items = [reshard([s[i] for s in srcs], n, meshes, f"{path}[{i}]", stats) for i in range(len(x))]
        return [type(x)(it[r] for it in items) for r in range(n)]
    for s in srcs[1:]:  # replicated value: must agree across ranks
        same = torch.equal(s, x) if isinstance(x, torch.Tensor) else s == x
        if not same:
            raise SystemExit(f"{path}: non-DTensor value differs across ranks")
    return [copy.deepcopy(x) for _ in range(n)]


def verify(objs, n, path):
    x = objs[0]
    if isinstance(x, DTensor):
        rows = sum(o._local_tensor.shape[0] for o in objs)
        if rows != x.shape[0] or any(o.device_mesh._flatten_mesh_list != tuple(range(n)) for o in objs):
            raise SystemExit(f"verify {path}: bad shards ({rows} rows for shape {tuple(x.shape)})")
        return 1
    if isinstance(x, dict):
        return sum(verify([o[k] for o in objs], n, f"{path}.{k}") for k in x)
    if isinstance(x, (list, tuple)):
        return sum(verify([o[i] for o in objs], n, f"{path}[{i}]") for i in range(len(x)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("actor_dir")
    ap.add_argument("--to", type=int, required=True)
    ap.add_argument("--from", dest="src", type=int, default=None, help="default: fsdp_config.json")
    args = ap.parse_args()
    d = args.actor_dir
    src = args.src or json.load(open(os.path.join(d, "fsdp_config.json")))["world_size"]
    n = args.to
    print(f"reshard {d}: world size {src} -> {n}", flush=True)

    for kind in ("model", "optim"):
        outs = [os.path.join(d, f"{kind}_world_size_{n}_rank_{r}.pt") for r in range(n)]
        if all(os.path.exists(p) for p in outs):
            print(f"  {kind}: already present, skipping", flush=True)
            continue
        t0 = time.time()
        srcs = [load(os.path.join(d, f"{kind}_world_size_{src}_rank_{r}.pt")) for r in range(src)]
        stats = {"dtensors": 0, "numel": 0}
        new = reshard(srcs, n, [None], kind, stats)
        if stats["dtensors"] == 0:
            raise SystemExit(f"{kind}: no DTensors found; not a DTensor sharded checkpoint")
        del srcs
        for r, p in enumerate(outs):
            torch.save(new[r], p + ".tmp")
            os.replace(p + ".tmp", p)
            new[r] = None
        print(f"  {kind}: {stats['dtensors']} tensors, {stats['numel'] / 1e9:.2f}B elements, "
              f"{time.time() - t0:.0f}s", flush=True)

    for r in range(n):
        dst = os.path.join(d, f"extra_state_world_size_{n}_rank_{r}.pt")
        if not os.path.exists(dst):
            shutil.copyfile(os.path.join(d, f"extra_state_world_size_{src}_rank_{r % src}.pt"), dst)

    # Re-read the written files: every DTensor's new shards cover its full shape on an n-rank mesh.
    for kind in ("model", "optim"):
        news = [load(os.path.join(d, f"{kind}_world_size_{n}_rank_{r}.pt")) for r in range(n)]
        print(f"  verify {kind}: {verify(news, n, kind)} tensors OK", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
