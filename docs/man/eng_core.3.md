# eng_core(3) - interface C entre le programme et un moteur

## Synopsis

```
#include "eng_core.h"

uint32_t eng_abi_version(void);
int32_t  eng_create(const eng_options*, eng_progress_fn, void* user, eng_engine** out, char* error, size_t error_size);
void     eng_destroy(eng_engine*);
int32_t  eng_generate(eng_engine*, const eng_request*, eng_text_fn, void* user, eng_finish*, char* error, size_t error_size);
void     eng_cancel(eng_engine*);
int32_t  eng_get_metrics(eng_engine*, eng_metrics* out);
size_t   eng_model_id(eng_engine*, char* buffer, size_t size);
```

Facultatif, dans `eng_segments.h` :

```
size_t   eng_probe(eng_engine*, const char* name, char* buffer, size_t size);
int32_t  eng_generate_segments(eng_engine*, const eng_request*, const eng_segment*, size_t segment_count,
                               eng_text_fn, void* user, eng_finish*, char* error, size_t error_size);
```

## Description

Chaque moteur est une DLL qui exporte ces fonctions, version 1. Les textes sont en UTF-8 avec une longueur explicite. L'appelant met `sizeof` de la structure dans `struct_size`.

`eng_create`
: Charge le modèle. Bloquant. La fonction de progression reçoit les octets faits et le total ; une valeur non nulle annule.

`eng_generate`
: Écrit une réponse. Bloquant, une seule à la fois. Le texte arrive par morceaux, en caractères entiers.

`eng_cancel`
: Arrête la réponse en cours. Appelable depuis tout fil.

`eng_get_metrics`
: Mesures. Appelable depuis tout fil. Une valeur non mesurée vaut `NaN` ou `ENG_U64_UNKNOWN`.

`eng_destroy`
: Libère le moteur. Aucun autre appel ne doit être en cours.

`eng_probe`
: Sonde en JSON : `probes`, `about`, `cycles`, `timeline`, `loading` ou `tools`. `0` : sonde absente.

`eng_generate_segments`
: Comme `eng_generate`, mais l'invite est fournie déjà découpée en texte et en tokens de contrôle. Sert aux appels d'outils.

## Valeur de retour

`ENG_OK` (0), `ENG_E_INVALID` (1), `ENG_E_NOT_READY` (2), `ENG_E_CONTEXT` (3), `ENG_E_FILE` (4), `ENG_E_MEMORY` (5), `ENG_E_GPU` (6), `ENG_E_CANCELLED` (7), `ENG_E_INTERNAL` (8).

## Fichiers

`rust/host/include/eng_core.h`, `rust/host/include/eng_segments.h`, `docs/contracts/MOTEURS.md`

## Voir aussi

`kroll-engine`(1), `kroll-http`(7)
