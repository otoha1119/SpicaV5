#!/bin/bash
# ablation/SRCycleGAN/train.sh — SR-CycleGAN の学習の入口（**Docker コンテナの中で実行**。通常はホストの bash start_ablation.sh <マシン> SRCycleGAN から呼ばれる）。
#   マシンごとの値（データの場所、worker 数、GPU の有無）を configs/machines.yaml から読んで train.py に渡す。そのほかの設定は configs/train.yaml。
#   環境変数: SPICA_MACHINE（必須）、SPICA_RUN_NAME（新規の run 名。start_ablation.sh がホストの時刻で渡す）、
#             SPICA_RESUME=<run> と SPICA_RESUME_TAG=latest|<epoch>（再開）、SPICA_TB_PORT（この run の TensorBoard。無ければ立てない）
#   引数: --allow_concurrent を付けると、ほかの学習が動いていても始める。残りの --flag は train.py にそのまま渡す（yaml より優先）。
set -euo pipefail
cd "$(dirname "$0")"
MACHINE="${SPICA_MACHINE:?SPICA_MACHINE が未設定です。bash start_ablation.sh から起動するか、export SPICA_MACHINE=<machine> してください}"

ALLOW_CONCURRENT=0; ARGS=()
for a in "$@"; do
  if [ "$a" = "--allow_concurrent" ]; then ALLOW_CONCURRENT=1; else ARGS+=("$a"); fi
done

# 同じコンテナでほかの学習が動いていたら止まる（GPU と本体のメモリがあふれるため。2026-11-12 の PC3 の件）
if [ "$ALLOW_CONCURRENT" = 0 ]; then
  for p in /proc/[0-9]*; do
    [ "$p" = "/proc/$$" ] && continue
    cmd="$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null || true)"
    case "$cmd" in
      *python*train.py*|*python*run_train.py*|*python*train_*.py*)
        echo "[train.sh] ほかの学習が動いています（pid ${p#/proc/}: $cmd）。終わってから起動するか、--allow_concurrent を付けてください" >&2
        exit 2 ;;
    esac
  done
fi

IFS=$'\t' read -r EID_DIR PCD1024_DIR NUM_THREADS GPU_GEN RUNS_ROOT < <(python - "$MACHINE" <<'PYEOF'
import sys, yaml
name = sys.argv[1]
m = yaml.safe_load(open("../../configs/machines.yaml", encoding="utf-8"))
if name not in m:
    sys.exit(f"[train.sh] configs/machines.yaml にエントリ '{name}' がありません。候補: {list(m)}")
keys = ("eid_dir", "pcd1024_dir", "num_threads", "gpu_gen", "ablation_runs_checkpoints_dir")
missing = [k for k in keys if k not in m[name]]
if missing:
    sys.exit(f"[train.sh] machines.yaml の '{name}' にキーがありません: {missing}")
print("\t".join(str(m[name][k]) for k in keys))
PYEOF
)
if [ "$GPU_GEN" = 0 ]; then GPU_IDS="-1"; else GPU_IDS="0"; fi   # gpu_gen 0 = CPU

MACHINE_ARGS=(--checkpoints_dir "$RUNS_ROOT/SRCycleGAN" --eid_dir "$EID_DIR" --pcd1024_dir "$PCD1024_DIR" --num_threads "$NUM_THREADS" --gpu_ids "$GPU_IDS" --tb_port "${SPICA_TB_PORT:-0}")
if [ -n "${SPICA_RESUME:-}" ]; then
  python train.py --config configs/train.yaml --name "$SPICA_RESUME" --continue_train true --epoch "${SPICA_RESUME_TAG:-latest}" "${MACHINE_ARGS[@]}" ${ARGS[@]+"${ARGS[@]}"}
else
  NAME="${SPICA_RUN_NAME:?SPICA_RUN_NAME が未設定です（新規の run 名 yyyy_mmdd_HHMM。bash start_ablation.sh から起動すると渡されます）}"
  python train.py --config configs/train.yaml --name "$NAME" "${MACHINE_ARGS[@]}" ${ARGS[@]+"${ARGS[@]}"}
fi
