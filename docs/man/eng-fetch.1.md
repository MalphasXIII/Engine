# eng-fetch(1) - télécharge et vérifie les fichiers d'un modèle

## Synopsis

```
eng-fetch plan --manifest FICHIER
eng-fetch get --manifest FICHIER [--only NOM]... [--connections N] [--json]
eng-fetch verify --manifest FICHIER [--only NOM]... [--json]
eng-fetch copy --manifest FICHIER [--only NOM]... [--json]
```

## Description

Lit une liste de fichiers, les télécharge avec reprise, contrôle leur taille et leur empreinte SHA-256, puis les copie si demandé. Un fichier sans empreinte connue reste en `.part`. Le format de la liste est décrit dans `model-manifest`(5).

## Commandes

`plan`
: Affiche la place nécessaire et les destinations. Ne télécharge rien.

`get`
: Télécharge, ou reprend un téléchargement interrompu.

`verify`
: Recalcule l'empreinte des fichiers présents.

`copy`
: Copie chaque fichier vers ses dossiers `copies`, puis relit la copie.

## Options

`--manifest` *FICHIER*
: Liste des fichiers. Obligatoire.

`--only` *NOM*
: Seulement ce fichier. Peut être répété.

`--connections` *N*
: Avec `get` : de 1 à 16 connexions. Par défaut : 4.

`--json`
: Progression en JSON.

## Environnement

`HF_TOKEN`
: Jeton Hugging Face, envoyé seulement à `https://huggingface.co`.

## Code de sortie

`0`
: Réussite.

`1`
: Au moins un fichier a échoué.

`2`
: Arguments incorrects.

`3`
: Disque plein.

`130`
: Arrêt demandé par Ctrl+C.

## Voir aussi

`model-manifest`(5), `kroll-engine`(1)
