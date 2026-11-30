#!/usr/bin/env bash
# Enregistre les cles Cloudflare TURN dans turn.env (a lancer SEUL, puis taper les valeurs).
APP="$(cd "$(dirname "$0")" && pwd)"
read -rp "TURN_KEY_ID : " K1
read -rsp "TURN_KEY_API_TOKEN (invisible) : " K2; echo
printf 'export TURN_KEY_ID=%s\nexport TURN_KEY_API_TOKEN=%s\n' "$K1" "$K2" > "$APP/turn.env"
chmod 600 "$APP/turn.env"
echo "Cles enregistrees dans $APP/turn.env"
