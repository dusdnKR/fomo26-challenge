#!/usr/bin/env bash
# Build the six open-track submission containers from a merged artefact dir.
#
#   ARTIFACTS  output of finetune.sh
#   OUTDIR     where the six .sif files go
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS=${ARTIFACTS:?set ARTIFACTS to the merged artefact directory} \
TRACK=open_track \
OUTDIR=${OUTDIR:-$PWD/containers/open_track} \
  bash "$HERE/../../inference/build_containers.sh"
