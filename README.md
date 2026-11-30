# Tete2bouc (Santa Live)

Remplacement de visage + effet de voix **en direct** (WebRTC), avec enregistrement MP4 et diffusion live (RTMP).
Tourne sur un pod GPU RunPod ; on l'utilise depuis un navigateur (PC ou Chrome Android).

## Contenu

| Fichier | Rôle |
|---|---|
| `app.py` | L'application (port 7860) |
| `requirements.txt` | Dépendances Python (versions testées) |
| `download_models.sh` | Télécharge inswapper, GFPGAN et buffalo_l |
| `install.sh` | Installation complète sur un pod RunPod classique (~5 min) |
| `setup_keys.sh` | Enregistre les clés Cloudflare TURN dans `turn.env` |
| `start.sh` | Lance l'appli |
| `Dockerfile` + `.github/workflows/docker.yml` | Image prête à l’emploi pour un template RunPod |

## Prérequis (une seule fois)

1. **Cloudflare** : dash.cloudflare.com → Realtime → TURN Server → Create. Noter le *Turn Token ID* et l'*API Token*.
2. **GitHub** : pousser ce dossier dans un dépôt (ne jamais y mettre `turn.env`, il est dans `.gitignore`).

## Option A — Pod RunPod classique (le plus simple)

Template : n'importe quelle image PyTorch/CUDA Ubuntu. Exposer le port HTTP **7860** et le TCP **22**.

```bash
cd /root
git clone https://github.com/Papyrus2024/Tete2bouc.git
bash Tete2bouc/install.sh
bash Tete2bouc/setup_keys.sh      # a lancer SEUL, puis taper les 2 cles
bash Tete2bouc/start.sh
```

Important : cloner dans `/root`, pas dans `/workspace` (le volume réseau refuse les permissions dont Git et Python ont besoin).
Les modèles sont mis en cache dans `/workspace/santa-models` : le pod suivant les retrouve sans les retélécharger.

## Option B — Template RunPod avec image Docker (démarrage rapide)

1. Pousser le dépôt sur GitHub : l'action **Build image Docker** construit `ghcr.io/papyrus2024/tete2bouc:latest` (~15 min la première fois).
2. Sur GitHub → Packages → `tete2bouc` → Package settings → rendre le paquet **public**
   (ou ajouter des identifiants de registre dans RunPod).
3. RunPod → **Secrets** → créer `turn_key_id` et `turn_key_api_token`.
4. RunPod → **Templates → New Template** :
   - Container image : `ghcr.io/papyrus2024/tete2bouc:latest`
   - Container disk : 30 Go — Volume : 20 Go monté sur `/workspace`
   - Expose HTTP ports : `7860` — Expose TCP ports : `22`
   - Variables d'environnement :
     - `TURN_KEY_ID` = `{{ RUNPOD_SECRET_turn_key_id }}`
     - `TURN_KEY_API_TOKEN` = `{{ RUNPOD_SECRET_turn_key_api_token }}`
5. Déployer un pod avec ce template : l'appli démarre toute seule sur
   `https://<ID_DU_POD>-7860.proxy.runpod.net`.

## Utilisation

- **Photo source** : image de face, nette (le terminal affiche `Visage source : OK`).
- **Voix** : micro normal / Père Noël (grave) / très grave. *Retour audio* : à cocher seulement avec un casque.
- **Qualité vidéo** : 1 (480 px, le plus fluide) → 4 (1280 px, HD).
- **Amélioration du visage (GFPGAN)** : visage plus net, un peu plus de calcul.
- **Enregistrer** : coche = démarre, décoche = sauvegarde dans `/workspace/recordings`.
  Le terminal affiche le lien `/gradio_api/file=...` à ouvrir après l'adresse du pod.
- **Live** : coller `rtmp://serveur/app/CLE` puis cocher *Diffuser en live* (720×1280 vertical, avec le son).

Pour un live public : utiliser un visage fictif (Père Noël), pas celui d'une personne réelle,
et signaler le contenu comme généré/modifié par IA comme l'exigent les plateformes.

## Réglages avancés (variables d'environnement)

| Variable | Défaut | Effet |
|---|---|---|
| `BITRATE_MAX` | `8000000` | Débit vidéo WebRTC maximum (bit/s) |
| `REC_DIR` | `/workspace/recordings` | Dossier des enregistrements |
| `MODELS_DIR` | `./models` | Dossier des modèles |
| `PORT` | `7860` | Port de l'interface |
