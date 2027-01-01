# Deux moteurs, une application

Décision de Kroll, 31 décembre 2026 : DeepSeek et NemoChonk restent deux moteurs séparés dans la même application.
L'interface trouve les mêmes sondes et les mêmes commandes des deux côtés.

## Fichiers

| Fichier | Sources | Rôle |
|---|---|---|
| `kroll-engine.exe` | `rust/host`, `rust/server` | configuration, HTTP, choix du moteur ; aucun calcul |
| `eng_deepseek.dll` | celles de la version installée (commit `7015a19`) | moteur DeepSeek |
| `eng_nemo.dll` | branche `nemochonk` | moteur NemoChonk |

Chaque DLL contient sa propre copie de tout ce qu'elle utilise (noyaux, pilotage de la carte, lecture des modèles).
Une modification faite pour l'un n'atteint jamais l'autre. Un seul moteur est en mémoire à la fois : l'application
appelle `eng_destroy`, puis charge l'autre.

## Interface binaire

Les deux DLL exportent `eng_core.h` sans changement, version 1 : `eng_abi_version`, `eng_create`, `eng_destroy`,
`eng_generate`, `eng_cancel`, `eng_get_metrics`, `eng_model_id`. Une valeur non mesurée est `NaN` ou `ENG_U64_UNKNOWN`,
rendue `null` en HTTP.

Un export de plus, facultatif. L'application le cherche par son nom ; s'il manque, les sondes ci-dessous manquent.

```c
/* JSON d'une sonde, UTF-8. Rend la longueur sans NUL et copie au plus size - 1 octets ; 0 = sonde absente de ce moteur.
   Tout fil, à tout moment. engine NULL : le eng_create en cours, pour "loading". */
size_t eng_probe(eng_engine* engine, const char* name, char* buffer, size_t size);
```

| `name` | Contenu | Coût |
|---|---|---|
| `probes` | `{"has":["cycles","timeline","loading"],"lacks":["ssd_read_bytes_per_s"]}` : sondes de ce moteur, et champs de `eng_metrics` qu'il n'a pas | nul |
| `about` | `{"name":"NemoChonk","modes":["exact"]}` ; engine peut être NULL | nul |
| `cycles` | 64 derniers cycles : `[{"n","ms","rows","kept"}]` | nul |
| `timeline` | moyenne de deux cycles mesurés toutes les demi-secondes environ ; `null` si rien n'a été mesuré depuis 2 s | mesure active 2 s après chaque demande |
| `loading` | `{"items":[{"id","n","done","total"}]}`, en octets, tous les éléments dès le début | nul |

## HTTP, identique pour les deux moteurs

- `GET /metrics` : les champs actuels, plus `"engine":"deepseek"|"nemo"` et `"probes":[…]`.
  - `cycles` est présent si la sonde existe.
  - `timeline` est présent si la sonde existe, `null` tant que rien n'est mesuré. La mesure ne tourne que si
    `GET /metrics?timeline=1` a été demandé depuis moins de 2 s.
  - `loading` est présent seulement pendant un chargement, avec `"model"`. Sans la sonde, il contient un seul élément
    `{"id":"total","done","total"}`, tiré de la fonction de progression de `eng_create`.
- `timeline.tracks[].id` : `cpu`, `gpu`, `vram`, `ram`, `pcie_down`, `pcie_up`.
  `timeline.steps[].id` : `draft`, `prune`, `verify`, `choose`, `experts_gpu`, `experts_cpu`, `copies`, `pick`.
  Un moteur qui n'a pas une piste ou une étape **ne l'envoie pas**. L'interface l'affiche comme non mesurée.
- `loading.items[].id` : `layer` (avec `n`), `embeddings`, `output`, `tokenizer`, `draft`, `card`, `warmup`, `total`.
- `GET /v1/models` : les deux modèles, avec `x_engine`, `x_loaded`, `x_path`, `x_found`, `x_bytes`.
- `POST /x/models/load {"model"}` : 202 ; 409 si une réponse est en cours d'écriture ou un chargement en cours.
- `POST /x/models/path {"model","path"}` : 200, ou 400 avec la raison en français ; sert au prochain chargement.
- `POST /v1/chat/completions` et l'arrêt : inchangés.

  `name` facultatif dans `loading.items` et `timeline.steps`, pour un nom propre à un moteur : `{"id":"draft","name":"DFlash 2"}`.
- `/v1/models` porte aussi `x_name` et `x_modes` (parmi `approx`, `performance`, `exact`), pour les deux moteurs.
- Un seul processus répond sur le même port avant, pendant et après un changement de moteur. Pendant : état `loading`.
  Échec : état `error`, et aucun `x_loaded` à `true`.
- Clé absente : ce moteur n'a pas cette sonde. Clé à `null` : pas encore mesuré.

**Règle : une sonde absente est annoncée absente, jamais remplacée par zéro ni par une estimation.** Une valeur calculée
et non mesurée porte `"computed": true`.

## Configuration, version 2

```json
{ "version": 2, "listen": "127.0.0.1:18080", "allowed_origins": [], "active": "nemo",
  "engines": {
    "deepseek": { "core": "eng_deepseek.dll", "model": "…", "draft": "…", "engram": "…", "speculation": true },
    "nemo":     { "core": "eng_nemo.dll", "model": "…", "draft": "…", "speculation": true } } }
```

Les réglages (mémoire, contexte, fils, mode, saut d'experts) sont propres à chaque moteur. Une configuration de
version 1 est lue telle quelle comme celle de DeepSeek.

## Avant de remplacer l'application

DeepSeek, recompilé depuis ses sources installées avec le seul ajout de `eng_probe` : même série de tests, réponses aussi
justes, vitesse au moins égale sur ses huit questions en mesures croisées. L'ancienne version est conservée. Kroll décide.
