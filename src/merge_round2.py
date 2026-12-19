"""merge_round2.py WORK_MODEL_DIR OUT_MODEL_DIR N_SHARDS

Merge one model's round-2 eval outputs into the results dir:
- ALFWorld shards -> one decisions/episodes JSONL each, with global episode ids (shard + n * episode)
- EAI dir copied as is
- raw shard dirs kept under alfworld_shards/
Copies file contents only (shutil.copyfile): /workspace is geesefs, which refuses the utime/chmod that
shutil.copy2/copytree do, and that error stopped the first merge after the first file.
"""
import json
import os
import shutil
import sys
from pathlib import Path


def copy_tree(src: Path, dst: Path) -> None:
    for root, _, files in os.walk(src):
        r = Path(root)
        (dst / r.relative_to(src)).mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(r / f, dst / r.relative_to(src) / f)


def main() -> None:
    src, dst, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    dst.mkdir(parents=True, exist_ok=True)
    for kind in ("decisions", "episodes"):
        out, stem = [], None
        for sh in range(n):
            for f in sorted((src / f"alfworld_shard{sh}").glob(f"alfworld_*_{kind}.jsonl")):
                stem = f.name
                for line in open(f):
                    r = json.loads(line)
                    r["shard"], r["episode"] = sh, sh + n * r["episode"]
                    for t in r.get("transcript", []):
                        t["episode"] = r["episode"]
                    out.append(r)
        if out:
            with open(dst / stem, "w") as g:
                g.writelines(json.dumps(r) + "\n" for r in out)
    for f in (src / "eai").iterdir():
        copy_tree(f, dst / f.name) if f.is_dir() else shutil.copyfile(f, dst / f.name)
    for sh in range(n):
        copy_tree(src / f"alfworld_shard{sh}", dst / "alfworld_shards" / f"shard{sh}")
    print("merged", dst, sorted(p.name for p in dst.iterdir()))


if __name__ == "__main__":
    main()
