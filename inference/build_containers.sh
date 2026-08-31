#!/usr/bin/env bash
# Build one .sif per FOMO26 queue from a --fit-final artefact directory.
#
# There are six queues, not one: task1..task5 and a combined task6_and_7, each
# with its own CLI contract. So a track means six containers sharing one
# encoder, which is the challenge's single-checkpoint rule expressed as a build
# step rather than a promise.
#
#   ARTIFACTS=<fit-final dir> TRACK=method_track ./build_containers.sh
#
# Env:
#   ARTIFACTS  --fit-final output dir (manifest.json, encoder.pth, weights) [required]
#   TRACK      method_track | open_track            (default: open_track)
#   TASKS      subset to build                      (default: all six)
#   OUTDIR     where the .sif files go              (default: ./containers/$TRACK)
#   BASE_SIF   pre-pulled base image, to skip twelve identical registry pulls
#   MKSQUASHFS_ARGS  e.g. "-comp zstd" or "-noI -noD -noF -noX" (see below)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRETRAIN="$HERE/../pretraining"
ARTIFACTS=${ARTIFACTS:?set ARTIFACTS to a --fit-final output directory}
TRACK=${TRACK:-open_track}
OUTDIR=${OUTDIR:-$PWD/containers/$TRACK}
TASKS=${TASKS:-"task1 task2 task3 task4 task5 task6_and_7"}
BUILDROOT=${BUILDROOT:-$PWD/build/$TRACK}

[ -f "$ARTIFACTS/manifest.json" ] || { echo "no manifest.json in $ARTIFACTS"; exit 1; }
[ -f "$ARTIFACTS/encoder.pth" ]   || { echo "no encoder.pth in $ARTIFACTS"; exit 1; }
command -v apptainer >/dev/null || { echo "apptainer not on PATH"; exit 1; }
mkdir -p "$OUTDIR" "$BUILDROOT"

# Which artefacts each queue actually needs. Shipping only these keeps the
# scalar containers ~100 MB smaller than the segmentation ones, instead of
# putting every task's weights in every image.
declare -A ENTRY=(
  [task1]=predict_task1.py [task2]=predict_task2.py [task3]=predict_task3.py
  [task4]=predict_task4.py [task5]=predict_task5.py [task6_and_7]=predict_task67.py)

# The per-task weight file is whatever fit-final recorded in the manifest, not a
# name hardcoded here, so a change in the artefact layout cannot silently copy
# the wrong file.
head_file_for() {
  python3 - "$ARTIFACTS/manifest.json" "$1" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print((m.get("tasks", {}).get(sys.argv[2], {}) or {}).get("file", ""))
PY
}

for t in $TASKS; do
  entry=${ENTRY[$t]:-}
  [ -n "$entry" ] || { echo "unknown task '$t'"; exit 1; }
  ctx="$BUILDROOT/$t"
  rm -rf "$ctx"; mkdir -p "$ctx"

  cp "$HERE/$entry"            "$ctx/predict.py"
  cp "$HERE/fomo_infer.py"     "$ctx/"
  cp "$PRETRAIN/swin_unetr.py" "$ctx/"          # the encoder architecture
  cp "$ARTIFACTS/manifest.json" "$ARTIFACTS/encoder.pth" "$ctx/"
  h=$(head_file_for "$t")
  if [ -n "$h" ]; then
    [ -f "$ARTIFACTS/$h" ] || { echo "$t: missing $ARTIFACTS/$h -- run --fit-final first"; exit 1; }
    cp "$ARTIFACTS/$h" "$ctx/"
  fi

  cat > "$ctx/requirements.txt" <<'REQ'
# torch/numpy come from the base image. numpy is pinned below 2 because the
# checkpoints were written under 1.x and monai 1.3 is not numpy-2 clean.
numpy<2
nibabel
monai==1.3.2
# swin_unetr.py's proj_out calls rearrange, which monai pulls in through
# optional_import -- so a missing einops is not an ImportError at start-up but
# an OptionalImportError in the middle of the first forward pass.
einops
REQ

  # task6_and_7 has no head, so its %files line is dropped rather than pointing
  # at a file that does not exist.
  headline=""
  [ -n "$h" ] && headline="    ./$h /app/$h"
  sed -e "s|@TASK@|$t|g" -e "s|@TRACK@|$TRACK|g" -e "s|@HEADFILE@|$headline|" \
      "$HERE/Apptainer.def.in" > "$ctx/Apptainer.def"

  # Build from an already-pulled copy of the same docker tag instead of fetching
  # it once per container.
  if [ -n "${BASE_SIF:-}" ]; then
    [ -f "$BASE_SIF" ] || { echo "BASE_SIF=$BASE_SIF does not exist"; exit 1; }
    sed -i -e "1s|.*|Bootstrap: localimage|" -e "2s|.*|From: $BASE_SIF|" \
        "$ctx/Apptainer.def"
    echo "    base: $BASE_SIF (localimage)"
  fi

  sif="$OUTDIR/${TRACK}_${t}.sif"
  echo "=== building $sif ==="
  # --ignore-fakeroot-command: unprivileged builds work without a setuid
  # fakeroot helper, which many clusters do not install.
  #
  # Built from inside $ctx: apptainer resolves %files sources against the
  # build-time CWD, not against the def file's directory, so `./predict.py`
  # would otherwise be looked up under whatever directory the caller stood in.
  #
  # MKSQUASHFS_ARGS lets a build turn off gzip. Compression makes the .sif
  # undeltaable: a changed encoder rewrites every block after it, so rsync
  # matches almost nothing between two containers that share a base image.
  # Uncompressed images are larger but transfer as differences.
  ( cd "$ctx" && apptainer build --ignore-fakeroot-command --force \
      ${MKSQUASHFS_ARGS:+--mksquashfs-args "$MKSQUASHFS_ARGS"} \
      "$sif" Apptainer.def )
  echo "    $(du -h "$sif" | cut -f1)  $sif"
done

echo
echo "built into $OUTDIR:"
ls -la "$OUTDIR"/*.sif 2>/dev/null || true
