# engine.json(5) - configuration de Kroll Engine

## Description

Fichier JSON en UTF-8, lu par `kroll-engine`(1). Par défaut : `config\engine.json` à côté du programme. Une clé inconnue est refusée. Les chemins relatifs des modèles partent du dossier de ce fichier.

Version 1 : un moteur, dans `eng_core.dll`. Version 2 : plusieurs moteurs, un seul en mémoire à la fois.

## Réglages d'un moteur

`model`
: Premier fichier GGUF du modèle. Obligatoire.

`draft`
: Modèle brouillon : DFlash 2 (`model.safetensors`, avec son `config.json` à côté) pour NemoChonk, DSpark (GGUF) pour DeepSeek.

`engram`
: Table Engram. DeepSeek seulement.

`search_dirs`
: Dossiers où chercher les autres parties du modèle. Obligatoire en version 1, même vide.

`default_mode`
: `exact`, `performance` ou `approx`. Obligatoire.

`vram_limit_mib`, `ram_limit_mib`
: Mémoire au plus, en Mio. `null` : automatique.

`context_max`
: Longueur maximale de la conversation, en tokens. `null` : automatique.

`cpu_threads`
: Fils du processeur. `null` : automatique.

`max_skipped_weight`
: Part du poids des experts qui peut être sautée en mode rapide, de 0 à 1. Obligatoire en version 1 ; 0,35 par défaut en version 2.

`speculation`
: Utiliser le brouillon. Obligatoire en version 1 ; vrai par défaut en version 2.

## Réglages du serveur

`version`
: `1` ou `2`.

`listen`
: Adresse et port, par exemple `127.0.0.1:8080`. Une adresse non locale exige `ENG_API_KEY`.

`allowed_origins`
: Pages web autorisées à appeler le serveur. Vide : aucune. Obligatoire en version 1, même vide.

`tailscale`
: Facultatif : `{"port": 8080, "devices": ["100.100.0.5"]}`. Deuxième écoute, sur l'adresse Tailscale du PC, pour les seuls appareils listés.

## Version 2 seulement

`active`
: Moteur chargé au démarrage. Changé par le programme quand on change de modèle.

`engines`
: Un objet par moteur, avec les réglages ci-dessus et deux clés de plus : `core`, DLL à côté du programme (obligatoire), et `id`, nom donné aux clients (par défaut, la clé du moteur).

## Exemples

Version 1, avec NemoChonk :

```
{
  "version": 1,
  "model": "C:/Models/NemoChonk/modele-00001-of-00002.gguf",
  "draft": "C:/Models/DFlash2/model.safetensors",
  "engram": null,
  "search_dirs": [],
  "listen": "127.0.0.1:8080",
  "allowed_origins": [],
  "default_mode": "exact",
  "vram_limit_mib": null,
  "ram_limit_mib": null,
  "context_max": 131072,
  "cpu_threads": null,
  "max_skipped_weight": 0.35,
  "speculation": true
}
```

Version 2, avec les deux moteurs :

```
{
  "version": 2,
  "listen": "127.0.0.1:8080",
  "active": "nemo",
  "engines": {
    "nemo": {
      "core": "eng_nemo.dll",
      "model": "C:/Models/NemoChonk/modele-00001-of-00002.gguf",
      "draft": "C:/Models/DFlash2/model.safetensors",
      "default_mode": "exact",
      "context_max": 131072
    },
    "deepseek": {
      "core": "eng_deepseek.dll",
      "model": "C:/Models/DeepSeek/modele-00001-of-00005.gguf",
      "draft": "C:/Models/DeepSeek/dspark.gguf",
      "engram": "D:/Models/engram.gguf",
      "default_mode": "approx"
    }
  }
}
```

## Notes

NemoChonk lit aussi, s'il existe, un relevé d'usage des experts nommé comme le premier fichier du modèle, suivi de `.nc_eprof`. Il sert à placer les experts au démarrage. Aucun programme de ce dépôt ne le fabrique.

## Voir aussi

`kroll-engine`(1), `kroll-http`(7)
