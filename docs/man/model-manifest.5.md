# model-manifest(5) - liste de fichiers pour eng-fetch

## Description

Fichier JSON en UTF-8, lu par `eng-fetch`(1) et par `install\kroll.ps1`. Une clé inconnue est refusée par `eng-fetch`.

## Clés

`version`
: `1`.

`min_free_bytes`
: Place à laisser libre sur chaque disque, en octets.

`files`
: Liste des fichiers, non vide.

## Clés d'un fichier

`name`
: Nom du fichier, sans dossier.

`url`
: Adresse de téléchargement.

`size`
: Taille en octets.

`sha256`
: Empreinte de 64 caractères hexadécimaux, ou `null` si elle est inconnue.

`directory`
: Dossier de destination. Un chemin relatif part du dossier de la liste ; `..` est refusé.

`copies`
: Autres dossiers, pour la commande `copy`. Facultatif.

`ranges`
: Parties à prendre dans un gros fichier : liste de `{"offset": N, "size": N}`. Leur somme doit valoir `size`. Facultatif.

## Exemple

```
{
  "version": 1,
  "min_free_bytes": 32212254720,
  "files": [
    {
      "name": "modele-00001-of-00002.gguf",
      "url": "https://huggingface.co/DEPOT/resolve/REVISION/modele-00001-of-00002.gguf",
      "size": 39453921216,
      "sha256": null,
      "directory": "C:/Models/NemoChonk",
      "copies": [],
      "ranges": null
    }
  ]
}
```

## Voir aussi

`eng-fetch`(1), `kroll-ps1`(1)
