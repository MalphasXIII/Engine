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

## Charger et décharger

« Charger » apparaît sur la page Discussion quand le moteur est éteint, et dans Modèles. « Décharger » est à côté du modèle chargé, en bas à gauche, et dans Modèles. Décharger libère la RAM et la mémoire de la carte ; si le moteur travaille, la fenêtre demande confirmation, car la réponse en cours sera coupée.

Un moteur chargé par ce bouton reste chargé quand la fenêtre se ferme.

Ces boutons demandent deux fichiers à côté de `eng-ui.exe`. Sans eux, ils n'apparaissent pas.

## Fichiers

`kroll-launch.exe`
: Programme qui démarre et arrête le serveur. Voir `kroll-launch`(1).

`moteur.txt`
: Commande du serveur, sur la première ligne, en UTF-8. Mettre le chemin complet du programme, entre guillemets s'il contient des espaces.

Exemple de `moteur.txt` :

```
"C:\Kroll Engine\kroll-engine.exe" serve
```

`config\engine.json`, à côté du programme nommé dans `moteur.txt`, donne le nom du modèle affiché quand le moteur est éteint.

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
