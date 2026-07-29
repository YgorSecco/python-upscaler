#!/usr/bin/env bash
# Run one image through several models so you can eyeball which one suits your art before
# committing to a batch. Different models disagree a lot on illustration/pixel/UI art.
#
#   ./recipes/compare-models.sh <image> [out-dir]
#   MODELS="weights/4x-UltraSharp.pth weights/4xNomos8kDAT.safetensors" \
#     ./recipes/compare-models.sh sample.png out/
#   ENSEMBLE=1 ./recipes/compare-models.sh sample.png out/
#
# Writes out/<stem>--<model-name>.png, one per model. Default MODELS = every weights file present.
# Env: MODELS (space-separated paths) · ENSEMBLE=1 · SCALE · PYTHON
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"

IMG="${1:-}"
OUT="${2:-$ROOT/out}"
if [ -z "$IMG" ]; then
  echo "usage: $0 <image> [out-dir]" >&2
  exit 1
fi
[ -f "$IMG" ] || { echo "no such file: $IMG" >&2; exit 1; }

PY="${PYTHON:-}"
[ -z "$PY" ] && [ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
[ -z "$PY" ] && PY="python3"

if [ -z "${MODELS:-}" ]; then
  shopt -s nullglob
  MODELS="$(echo "$ROOT"/weights/*.pth "$ROOT"/weights/*.safetensors)"
  shopt -u nullglob
fi
[ -n "${MODELS// /}" ] || { echo "no weights found; set MODELS=... (see README > Loading new weights)" >&2; exit 1; }

ARGS=()
[ "${ENSEMBLE:-0}" = "1" ] && ARGS+=(--ensemble)
[ -n "${SCALE:-}" ] && ARGS+=(--scale "$SCALE")

mkdir -p "$OUT"
stem="$(basename "$IMG")"; stem="${stem%.*}"

for model in $MODELS; do
  if [ ! -f "$model" ]; then
    echo "warn: skipping missing weights $model" >&2
    continue
  fi
  tag="$(basename "$model")"; tag="${tag%.*}"
  echo "==> $tag"
  "$PY" "$ROOT/upscale.py" "$IMG" "$OUT/$stem--$tag.png" --weights "$model" "${ARGS[@]}"
done

echo "done -> $OUT/$stem--*.png"
