#!/usr/bin/env bash
# Follow-up to pilot 0: does replay-into-weights overtake retrieval on the
# tool's aggregate outputs (grade, severity) as experience grows to 16k runs?
# Pre-registered kill rule (RESULTS_pilot0.md): retire unless, at N=16384, replay
# beats knn@4000 by > 0.05 on BOTH grade and severity accuracy, with the paired
# bootstrap 95% CI above 0, on BOTH model sizes. replaymatched separates more
# experience from more optimizer steps.
set -euo pipefail
cleanup() {
  if [ "${KEEP_POD:-0}" != 1 ] && [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
    runpodctl stop pod "$RUNPOD_POD_ID" || true
  fi
}
trap cleanup EXIT
BRANCH=${BRANCH:-claude/project-thread-17on52}
WORK=${WORK:-/workspace}
cd "$WORK"
if [ ! -d dreaming-lora ]; then
  git clone --depth 1 -b "$BRANCH" https://github.com/bsovocool16/dreaming-lora.git
else
  (cd dreaming-lora && git fetch --depth 1 origin "$BRANCH" && git checkout -q FETCH_HEAD)
fi
pip install -q "vllm>=0.10" peft rank_bm25 csp-toolkit==0.9.0
cd dreaming-lora/rescue/pilot
export PILOT_NS=${PILOT_NS:-1024,4096,16384} PILOT_N_EVAL=${PILOT_N_EVAL:-1000} PILOT_BUDGETS=4000
MODELS=${MODELS:-"Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3-1.7B"}
if [ "${SMOKE:-0}" = 1 ]; then export PILOT_NS=32,64 PILOT_N_EVAL=20; MODELS="Qwen/Qwen3-1.7B"; fi
for M in $MODELS; do
  export PILOT_MODEL=$M
  OUT=$WORK/followup_$(basename "$M")${SMOKE:+_smoke}
  mkdir -p "$OUT"
  log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/progress.log"; }
  log "start $M"
  [ -f "$OUT/data.json" ] || python pilot.py data --out "$OUT"
  python pilot.py train --out "$OUT" --arm replay;        log "replay trained"
  python pilot.py train --out "$OUT" --arm replaymatched; log "matched trained"
  python pilot.py eval --out "$OUT";                      log "eval done"
  python pilot.py report --out "$OUT" | tee "$OUT/report.tsv"
  log "MODEL DONE $M"
done
tar czf "$WORK/followup${SMOKE:+_smoke}.tgz" --exclude='*.safetensors' -C "$WORK" $(cd "$WORK" && ls -d followup_*)
echo "ALL DONE -> $WORK/followup${SMOKE:+_smoke}.tgz"
