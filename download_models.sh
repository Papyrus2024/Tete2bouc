#!/usr/bin/env bash
# Telecharge les modeles dans le dossier donne (defaut : ./models). Ne retelecharge pas ce qui existe.
set -u
DIR="${1:-$(cd "$(dirname "$0")" && pwd)/models}"
PY="${PYTHON:-python3}"
mkdir -p "$DIR"

dl() {  # dl FICHIER URL [URL_DE_SECOURS...]
  local dest="$1"; shift
  [ -s "$dest" ] && { echo "OK (deja present) : $(basename "$dest")"; return 0; }
  for u in "$@"; do
    if wget -q --show-progress -O "$dest.part" "$u"; then mv "$dest.part" "$dest"; echo "OK : $(basename "$dest")"; return 0; fi
  done
  rm -f "$dest.part"; echo "ECHEC : $(basename "$dest")"; return 1
}

dl "$DIR/inswapper_128_fp16.onnx" \
  https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx || exit 1

dl "$DIR/gfpgan.onnx" \
  https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx \
  https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx \
  https://huggingface.co/hacksider/deep-live-cam/resolve/main/gfpgan-1024.onnx \
  || echo "GFPGAN absent : l'option d'amelioration du visage sera desactivee."

"$PY" - "$DIR" << 'PY'
import sys
from insightface.app import FaceAnalysis
FaceAnalysis(name="buffalo_l", root=sys.argv[1] + "/insightface", providers=["CPUExecutionProvider"])
print("OK : buffalo_l")
PY
