#!/usr/bin/env bash
# Upscale every image in a folder. A recipe pins the model + flags for one repeatable job, so the
# exact command that produced your assets is reviewable and rerunnable.
#
#   ./recipes/batch-folder.sh <input-dir> <output-dir>
#   MODEL=weights/4xNomos8kDAT.safetensors ENSEMBLE=1 ./recipes/batch-folder.sh art/ art-hd/
#   SCALE=2 FORCE=1 ./recipes/batch-folder.sh art/ art-hd/
#
# Env: MODEL (weights path) · ENSEMBLE=1 (geometric self-ensemble) · SCALE (final scale, default =
#      the model's native) · FORCE=1 (re-do outputs that already exist) · PYTHON (interpreter)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"

IN="${1:-}"
OUT="${2:-}"
if [ -z "$IN" ] || [ -z "$OUT" ]; then
  echo "usage: $0 <input-dir> <output-dir>" >&2
  exit 1
fi
[ -d "$IN" ] || { echo "not a directory: $IN" >&2; exit 1; }

MODEL="${MODEL:-$ROOT/weights/4x-UltraSharp.pth}"
[ -f "$MODEL" ] || { echo "weights not found: $MODEL  (see README > Loading new weights)" >&2; exit 1; }

# Prefer an explicit $PYTHON, then the repo venv, then whatever python3 is on PATH.
PY="${PYTHON:-}"
[ -z "$PY" ] && [ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
[ -z "$PY" ] && PY="python3"

ARGS=(--weights "$MODEL")
[ "${ENSEMBLE:-0}" = "1" ] && ARGS+=(--ensemble)
[ -n "${SCALE:-}" ] && ARGS+=(--scale "$SCALE")

mkdir -p "$OUT"
shopt -s nullglob nocaseglob

done_n=0 skipped=0
for src in "$IN"/*.png "$IN"/*.jpg "$IN"/*.jpeg "$IN"/*.webp; do
  name="$(basename "$src")"
  dst="$OUT/${name%.*}.png"
  if [ -f "$dst" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "skip (exists): $dst"
    skipped=$((skipped + 1))
    continue
  fi
  echo "==> $name"
  "$PY" "$ROOT/upscale.py" "$src" "$dst" "${ARGS[@]}"
  done_n=$((done_n + 1))
done

echo "done: $done_n upscaled, $skipped skipped -> $OUT  (model: $(basename "$MODEL") ${ARGS[*]:2})"
