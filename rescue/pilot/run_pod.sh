#!/usr/bin/env bash
# Runs the whole pilot on one GPU pod (A100 80GB or H100). Resumable: each
# stage skips work whose outputs already exist under $OUT.
#   bash run_pod.sh            full pilot
#   SMOKE=1 bash run_pod.sh    tiny end-to-end check (~10 min)
set -euo pipefail
BRANCH=${BRANCH:-claude/project-thread-17on52}
WORK=${WORK:-/workspace}
OUT=${OUT:-$WORK/pilot_out}
cd "$WORK"
if [ ! -d dreaming-lora ]; then
  git clone --depth 1 -b "$BRANCH" https://github.com/bsovocool16/dreaming-lora.git
else
  (cd dreaming-lora && git fetch --depth 1 origin "$BRANCH" && git checkout -q FETCH_HEAD)
fi
pip install -q "vllm>=0.10" peft rank_bm25 csp-toolkit==0.9.0
cd dreaming-lora/rescue/pilot
if [ "${SMOKE:-0}" = 1 ]; then
  export PILOT_NS=32,64 PILOT_N_EVAL=20 PILOT_BUDGETS=2000
  OUT=$WORK/pilot_smoke
fi
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/progress.log"; }
log "start model=${PILOT_MODEL:-default} out=$OUT"
[ -f "$OUT/data.json" ] || python pilot.py data --out "$OUT"
log "data done"
[ -f "$OUT/notes/rules_$(echo ${PILOT_NS:-64,256,1024,4096} | tr , '\n' | sort -n | tail -1).txt" ] || python pilot.py notes --out "$OUT"
log "notes done"
[ -f "$OUT/dreams.json" ] || python pilot.py dreams --out "$OUT"
log "dreams done"
python pilot.py train --out "$OUT" --arm replay
log "replay trained"
python pilot.py train --out "$OUT" --arm dream
log "dream trained"
python pilot.py eval --out "$OUT"
log "eval done"
python pilot.py report --out "$OUT" | tee "$OUT/report.tsv"
tar czf "$OUT.tgz" --exclude='*.safetensors' -C "$(dirname "$OUT")" "$(basename "$OUT")"
log "ALL DONE -> $OUT.tgz"
