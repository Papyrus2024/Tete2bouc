#!/usr/bin/env bash
# Lance Santa Live (pod classique ou image Docker).
APP="$(cd "$(dirname "$0")" && pwd)"
[ -f "$APP/turn.env" ] && . "$APP/turn.env"
[ -f "$APP/.models_path" ] && . "$APP/.models_path"
if [ -z "${TURN_KEY_ID:-}" ] || [ -z "${TURN_KEY_API_TOKEN:-}" ]; then
  echo "Cles TURN manquantes : lance 'bash $APP/setup_keys.sh' ou definis TURN_KEY_ID / TURN_KEY_API_TOKEN."
  [ -n "${SANTA_DOCKER:-}" ] && sleep infinity
  exit 1
fi
# Image Docker : demarre SSH si RunPod fournit une cle publique (pour scp / terminal)
if [ -n "${PUBLIC_KEY:-}" ] && command -v sshd >/dev/null && ! pgrep -x sshd >/dev/null; then
  mkdir -p ~/.ssh /run/sshd && echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys
  chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1; /usr/sbin/sshd
fi
# Arrete une ancienne instance encore active (sinon : "Cannot find empty port 7860")
if pkill -f "$APP/app.py" 2>/dev/null || pkill -f -x "python3? (v[0-9]|santa_live[_v0-9]*)\.py" 2>/dev/null; then
  echo "Ancienne instance arretee." ; sleep 3
fi
PY=python3
[ -x /root/santa-venv/bin/python ] && PY=/root/santa-venv/bin/python
cd "$APP"
if [ -n "${SANTA_DOCKER:-}" ]; then
  # en conteneur : relance automatique si l'appli s'arrete
  while true; do "$PY" "$APP/app.py"; echo "Redemarrage dans 5 s..."; sleep 5; done
else
  exec "$PY" "$APP/app.py"
fi
