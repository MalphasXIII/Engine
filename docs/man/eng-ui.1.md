# eng-ui(1) - fenêtre de Kroll Engine

## Synopsis

```
eng-ui [--url ADRESSE] [--data-dir DOSSIER]
```

## Description

Interface Windows native, noir et or ou claire. Elle parle au serveur en HTTP et ne fait aucun calcul du modèle. Quatre pages :

- **Discussion** (Ctrl+1) : conversations, réponse, mesures.
- **Live** (Ctrl+2) : écriture, lecture, cycles, mémoire et activité.
- **Modèles** (Ctrl+3) : modèle chargé, dossier, changement de modèle.
- **Réglages** (Ctrl+4).

Échap arrête la réponse en cours. La page Live fait mesurer les cycles par le moteur, ce qui ralentit l'écriture pendant qu'elle est ouverte.

## Options

`--url` *ADRESSE*
: Adresse du serveur. Par défaut : `http://127.0.0.1:8080`.

`--data-dir` *DOSSIER*
: Dossier des conversations et des réglages. Par défaut : `%APPDATA%\KrollEngine`.

## Environnement

`ENG_API_KEY`
: Clé envoyée au serveur, s'il en demande une.

## Voir aussi

`kroll-engine`(1), `kroll-launch`(1), `kroll-http`(7)
