"""Smoke test for the async FSDP checkpoint writer (patches/trust-env.patch, VERL_ASYNC_CKPT=1).

  torchrun --nproc_per_node=2 src/smoke_async_ckpt.py OUT_DIR      (slurm/smoke_async_ckpt.sbatch)

Uses verl's real FSDPCheckpointManager on a tiny Qwen3 model wrapped in FSDP (2 ranks) and checks:
  1. async save returns before the write is done, and training can continue meanwhile;
  2. the files on disk are the snapshot taken at save time, not later in-place updates;
  3. every rank leaves its done marker and no *.tmp files remain;
  4. the async files load back (model + optimizer + extra) exactly like a synchronous save;
  5. AsyncCheckpointWriter.wait() logs while waiting, raises after the timeout, and surfaces write errors.
Prints "SMOKE OK" on success; any failed check raises.
"""
import os
import sys
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "external/TRUST/third_party/verl_v0.6.1_checklist"))
from verl.utils.checkpoint import fsdp_checkpoint_manager as fcm  # noqa: E402


def log(msg):
    if dist.get_rank() == 0:
        print(f"[smoke] {msg}", flush=True)


def build(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=128)
    model = FSDP(Qwen3ForCausalLM(cfg).cuda(), device_id=torch.cuda.current_device(), use_orig_params=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    return model, opt, sched


def train_steps(model, opt, sched, n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed + dist.get_rank())
    for _ in range(n):
        ids = torch.randint(0, 512, (2, 32), device="cuda", generator=g)
        model(input_ids=ids, labels=ids).loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()


def full_params(model):
    with FSDP.summon_full_params(model):
        return {k: v.detach().cpu().clone() for k, v in model.named_parameters()}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def local(t):
    """Plain local tensor of a ShardedTensor / DTensor / Tensor."""
    if hasattr(t, "local_tensor"):
        return t.local_tensor()
    if hasattr(t, "to_local"):
        return t.to_local()
    return t


def manager(model, opt, sched):
    return fcm.FSDPCheckpointManager(model=model, optimizer=opt, lr_scheduler=sched)


def check_writer_unit(out):
    """Writer timeout/logging/error paths, on rank 0 only (no collectives)."""

    class Slow:  # stands in for a BytesIO whose write takes `s` seconds
        def __init__(self, s):
            self.s = s

        def getbuffer(self):
            time.sleep(self.s)
            return b"x"

        def close(self):
            pass

    d = os.path.join(out, "writer_unit")
    os.makedirs(d, exist_ok=True)
    os.environ.update(VERL_ASYNC_CKPT_LOG_S="1", VERL_ASYNC_CKPT_TIMEOUT_S="2")
    w = fcm.AsyncCheckpointWriter(rank=0)
    w.submit(d, [(os.path.join(d, "slow.pt"), Slow(4))], "done")
    try:
        w.wait()
        raise AssertionError("expected a timeout")
    except RuntimeError as e:
        assert "still running" in str(e), e
    log("writer: timeout raised as expected")
    w._thread.join()  # let the slow write finish before reusing the writer
    w._thread = None

    os.environ["VERL_ASYNC_CKPT_TIMEOUT_S"] = "30"
    w.submit(d, [(os.path.join(d, "slow2.pt"), Slow(3))], "done2")
    w.wait()  # logs "waiting ..." about twice, then succeeds
    assert os.path.exists(os.path.join(d, "done2")) and os.path.exists(os.path.join(d, "slow2.pt"))
    log("writer: slow write waited for (with progress logs) and completed")

    w.submit(d, [(os.path.join(d, "no/such/dir/x.pt"), Slow(0))], "done3")
    try:
        w.wait()
        raise AssertionError("expected the write error to surface")
    except RuntimeError as e:
        assert "failed" in str(e) and isinstance(e.__cause__, OSError), e
    assert not os.path.exists(os.path.join(d, "done3"))
    log("writer: write error surfaced by wait(), no done marker")
    os.environ.update(VERL_ASYNC_CKPT_LOG_S="300", VERL_ASYNC_CKPT_TIMEOUT_S="1800")


def main():
    out = sys.argv[1]
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    model, opt, sched = build()
    train_steps(model, opt, sched, 2, seed=1)
    ref = full_params(model)

    # 1. async save, then keep training while it writes
    os.environ["VERL_ASYNC_CKPT"] = "1"
    m = manager(model, opt, sched)
    apath = os.path.join(out, "async/global_step_2/actor")
    t0 = time.time()
    m.save_checkpoint(apath, global_step=2)
    log(f"async save_checkpoint returned in {time.time() - t0:.2f}s")
    train_steps(model, opt, sched, 3, seed=2)  # mutates params + optimizer state in place
    assert not same(full_params(model), ref), "training after save should change the params"
    m.wait_for_pending_save()
    dist.barrier()

    # 3. markers, no leftovers
    assert fcm.async_done_count(apath, ws) == ws, os.listdir(apath)
    assert not [f for f in os.listdir(apath) if f.endswith(".tmp")], os.listdir(apath)
    log(f"all {ws} done markers present, no .tmp files: {sorted(os.listdir(apath))}")

    # 2 + 4. reload into a fresh model: must equal the snapshot taken at save time
    model2, opt2, sched2 = build(seed=123)
    manager(model2, opt2, sched2).load_checkpoint(apath)
    assert same(full_params(model2), ref), "async checkpoint does not match the params at save time"
    steps = {int(s["step"]) for s in opt2.state_dict()["state"].values()}
    assert steps == {2}, f"optimizer step in checkpoint should be 2, got {steps}"
    assert sched2.last_epoch == 2, sched2.last_epoch
    log("async checkpoint reloads to the save-time snapshot (params, optimizer step=2, scheduler)")

    # 4b. sync save of the reloaded state gives byte-identical-in-value files
    os.environ["VERL_ASYNC_CKPT"] = "0"
    spath = os.path.join(out, "sync/global_step_2/actor")
    manager(model2, opt2, sched2).save_checkpoint(spath, global_step=2)
    dist.barrier()
    for kind in ("model", "optim"):
        f = f"{kind}_world_size_{ws}_rank_{rank}.pt"
        a = torch.load(os.path.join(apath, f), weights_only=False)
        s = torch.load(os.path.join(spath, f), weights_only=False)
        flat_a = [local(t) for t in torch.utils._pytree.tree_leaves(a) if torch.is_tensor(t)]
        flat_s = [local(t) for t in torch.utils._pytree.tree_leaves(s) if torch.is_tensor(t)]
        assert flat_a and len(flat_a) == len(flat_s), (kind, len(flat_a), len(flat_s))
        assert all(torch.equal(x, y) for x, y in zip(flat_a, flat_s)), f"{kind} shard differs: async vs sync"
    log("async and sync shards hold identical tensors")

    # 1b. a second async save waits for nothing (previous write done) and replaces stale markers
    os.environ["VERL_ASYNC_CKPT"] = "1"
    m.save_checkpoint(os.path.join(out, "async/global_step_5/actor"), global_step=5)
    m.wait_for_pending_save()
    dist.barrier()
    assert fcm.async_done_count(os.path.join(out, "async/global_step_5/actor"), ws) == ws

    if rank == 0:
        check_writer_unit(out)
    dist.barrier()
    log("SMOKE OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
