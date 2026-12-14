"""Unit test for reshard_fsdp.py on synthetic 8-rank DTensor shards (CPU): sbatch resume/test_reshard.sbatch"""
import os, sys, tempfile, json, torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reshard_fsdp as R
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
dist.init_process_group("gloo", rank=0, world_size=1)
mesh = DeviceMesh("cpu", torch.arange(8), mesh_dim_names=("fsdp",), _init_backend=False)
fulls = {"a.weight": torch.randn(37, 5), "b.bias": torch.randn(3), "emb": torch.randn(64, 4)}
def shards(full):
    ch = list(torch.chunk(full, 8, 0)); ch += [full.new_empty((0, *full.shape[1:]))] * (8 - len(ch))
    meta = TensorMeta(full.shape, full.stride(), full.dtype)
    return [DTensor(c.clone(), DTensorSpec(mesh, (Shard(0),), meta), requires_grad=False) for c in ch]
d = tempfile.mkdtemp()
json.dump({"FSDP_version": 1, "world_size": 8}, open(f"{d}/fsdp_config.json", "w"))
ms = {k: shards(v) for k, v in fulls.items()}
for r in range(8):
    torch.save({k: ms[k][r] for k in fulls}, f"{d}/model_world_size_8_rank_{r}.pt")
    torch.save({"state": {k: {"step": torch.tensor(7.), "exp_avg": ms[k][r], "exp_avg_sq": ms[k][r]} for k in fulls},
                "param_groups": [{"lr": 3e-6, "params": list(fulls)}]}, f"{d}/optim_world_size_8_rank_{r}.pt")
    torch.save({"rng": r, "lr_scheduler": {"x": 1}}, f"{d}/extra_state_world_size_8_rank_{r}.pt")
sys.argv = ["x", d, "--to", "4"]; R.main()
for k, full in fulls.items():
    got = [torch.load(f"{d}/model_world_size_4_rank_{r}.pt", weights_only=False)[k] for r in range(4)]
    exp = list(torch.chunk(full, 4, 0))
    for r, g in enumerate(got):
        assert g.device_mesh._flatten_mesh_list == (0, 1, 2, 3) and g.shape == full.shape
        e = exp[r] if r < len(exp) else full[:0]
        assert torch.equal(g._local_tensor, e), (k, r)
        assert g._local_tensor.untyped_storage().nbytes() == e.numel() * e.element_size(), "view saved whole storage"
o = torch.load(f"{d}/optim_world_size_4_rank_3.pt", weights_only=False)
assert o["state"]["emb"]["step"].item() == 7 and torch.equal(o["state"]["emb"]["exp_avg"]._local_tensor, torch.chunk(fulls["emb"], 4)[3])
assert torch.load(f"{d}/extra_state_world_size_4_rank_2.pt", weights_only=False)["rng"] == 2
live = DeviceMesh("cpu", torch.arange(4), mesh_dim_names=("fsdp",), _init_backend=False)
assert got[0].device_mesh._flatten_mesh_list == live._flatten_mesh_list and got[0].device_mesh.mesh.shape == live.mesh.shape \
    and got[0].device_mesh.mesh_dim_names == live.mesh_dim_names and got[0].device_mesh._thread_id == live._thread_id
print("ALL TESTS PASSED")
