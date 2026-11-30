#!/usr/bin/env bash
# Installation sur un pod RunPod "classique" (Ubuntu + GPU NVIDIA). Duree : ~5 min.
# A lancer depuis un dossier sur le disque du conteneur (/root), PAS depuis /workspace.
set -e
APP="$(cd "$(dirname "$0")" && pwd)"
VENV=/root/santa-venv
export PIP_CACHE_DIR=/root/.cache/pip

echo "==> Paquets systeme"
apt-get update -qq
apt-get install -y -qq --no-install-recommends ffmpeg build-essential python3-dev python3-venv wget nano >/dev/null

echo "==> Environnement Python ($VENV)"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
. "$VENV/bin/activate"
pip install -q -U pip
pip install -q -r "$APP/requirements.txt"
pip uninstall -y -q onnxruntime 2>/dev/null || true
pip install -q --force-reinstall --no-deps "onnxruntime-gpu==1.32.0"

echo "==> Modeles"
# Cache des modeles sur le volume reseau s'il est utilisable (gain de temps au prochain pod)
MODELS_DIR="$APP/models"
if mkdir -p /workspace/santa-models 2>/dev/null && touch /workspace/santa-models/.w 2>/dev/null; then
  MODELS_DIR=/workspace/santa-models
fi
PYTHON="$VENV/bin/python" bash "$APP/download_models.sh" "$MODELS_DIR"
echo "export MODELS_DIR=$MODELS_DIR" > "$APP/.models_path"

echo "==> Verification GPU"
"$VENV/bin/python" -c "import onnxruntime as o; o.preload_dlls(); p=o.get_available_providers(); print(p); assert 'CUDAExecutionProvider' in p"

echo
echo "Installation terminee."
[ -f "$APP/turn.env" ] || echo "Etape suivante : bash $APP/setup_keys.sh"
echo "Puis lancer : bash $APP/start.sh"
