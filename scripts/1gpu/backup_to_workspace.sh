#!/bin/bash
# Back up everything that lives only on the container disk to the persistent /workspace (user, 2026-12-18),
# before the step-375 branch starts. outputs/, data/ and models/ are already symlinks into /workspace/cisc451
# (final HF model: outputs/trust/hf/main-step<FINAL>); this script checks the final model is there and
# streams the rest as plain tars (geesefs: sequential writes only, no chmod, so tar keeps modes/symlinks):
#   repo.tar     the repo without venvs: code, .git, external/ (modified TRUST tree, EAI, ALFWorld),
#                rorqual-migration/ (training data + TRUST code drop), report/, docs/, patches/
#                (the data/models/outputs symlinks are stored as links, not followed)
#   eval_runs.tar  /root/eval_runs (eval work dirs, EAI prompts)
#   venvs.tar    .venv-trust, .venv-eval, .venv-eai, .venv-alfworld (rebuildable, but slow to rebuild)
# Each tar is hashed while streaming and again after a read-back from /workspace; any mismatch exits 1.
# Restore: tar -C /root -xf repo.tar && tar -C /root/CISC-451-Individual-Project -xf venvs.tar
#          && tar -C /root -xf eval_runs.tar
# BACKUP_TEST=1: tar only docs/ into a test dir (pipeline check).
set -euo pipefail
ROOT=/root/CISC-451-Individual-Project; cd "$ROOT"
DEST=/workspace/cisc451/backup/$(date +%Y%m%d-%H%M)
[ "${BACKUP_TEST:-0}" = 1 ] && DEST=/workspace/cisc451/backup/_test-$(date +%Y%m%d-%H%M%S)
mkdir -p "$DEST"
log() { echo "[$(date '+%F %T')] backup: $*"; }

put() {  # put <name> <tar args...>
  local name=$1; shift
  local t0=$SECONDS
  local h1 h2
  h1=$(tar -cf - "$@" | tee "$DEST/$name.tar" | sha256sum | cut -d' ' -f1)
  h2=$(sha256sum "$DEST/$name.tar" | cut -d' ' -f1)
  [ "$h1" = "$h2" ] || { log "$name: hash mismatch after read-back ($h1 vs $h2)"; exit 1; }
  echo "$h1  $name.tar" >> "$DEST/SHA256SUMS"
  log "$name.tar $(du -h --apparent-size "$DEST/$name.tar" | cut -f1) ok in $((SECONDS-t0)) s"
}

if [ "${BACKUP_TEST:-0}" = 1 ]; then put docs -C "$ROOT" docs; log "test ok: $DEST"; exit 0; fi

# 0. refresh /export with the round-2 results (already-copied files are skipped)
bash "$ROOT/outputs/runs/launch/make_export.sh"

# 1. final model: already on /workspace via the outputs symlink; check it is complete
FINAL_HF=$(ls -d outputs/trust/hf/main-step* | sed 's/.*main-step//' | sort -n | tail -1)
M=outputs/trust/hf/main-step$FINAL_HF
[ -f "$M/config.json" ] && ls "$M"/*.safetensors >/dev/null || { log "final model $M incomplete"; exit 1; }
log "final model on /workspace: $(readlink -f "$M") ($(du -sh --apparent-size "$M" | cut -f1))"

# 2. repo, eval work dirs, venvs
put repo -C /root --exclude='CISC-451-Individual-Project/.venv-*' CISC-451-Individual-Project
put eval_runs -C /root eval_runs
put venvs -C "$ROOT" .venv-trust .venv-eval .venv-eai .venv-alfworld

{ echo "backup $(date -Is)"; echo "final model: $(readlink -f "$M")"
  echo "git HEAD: $(git rev-parse HEAD)"; echo "--- git status"; git status --short
  echo "--- TRUST tree status"; git -C external/TRUST status --short
  echo "--- files"; ls -l "$DEST"; } > "$DEST/MANIFEST.txt"
log "done: $DEST"
