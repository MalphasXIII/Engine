# Contrat de module : `bench`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : Rust stable 1.101, édition 2024, cible `x86_64-pc-windows-msvc`. Doit passer `cargo build --release`, `cargo test` et `cargo clippy --all-targets -- -D warnings`. Dépendances autorisées, et aucune autre : `windows` (crate officielle de Microsoft), `serde` (avec `derive`) et `serde_json`. `unsafe` seulement là où il est indispensable, avec un commentaire `// SAFETY:`.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

Mesurer honnêtement le moteur à travers son API HTTP : vitesse, mémoire et qualité des réponses, dans des conditions reproductibles. Il produit le rapport de performance final du projet et sert à refuser une optimisation qui n'apporte rien.

Règle absolue : un nombre qui n'a pas été mesuré n'est jamais affiché comme une mesure. Il apparaît comme « non mesuré ».

## 2. Fichiers

```
rust/bench/Cargo.toml                (paquet : eng-bench, exécutable eng-bench.exe)
rust/bench/README.md
rust/bench/suites/speed.json
rust/bench/suites/quality.json
rust/bench/src/lib.rs, main.rs, *.rs
rust/bench/tests/*.rs                (avec un faux serveur, annoncé comme tel)
```

## 3. Interface figée

### Commandes

- `eng-bench run --suite <fichier> --out <dossier> [--url http://127.0.0.1:8080] [--mode exact|performance|approx] [--repeat n] [--label texte]`
- `eng-bench compare <rapport A> <rapport B> [--fail-if-slower pourcentage]`
- `eng-bench report <rapport.json>...` : écrit un seul document Markdown en français.

Codes de sortie : 0 réussi, 1 au moins une mesure échouée ou seuil dépassé, 2 mauvaise utilisation. Adresses locales seulement. Clé d'API optionnelle dans `ENG_API_KEY`, jamais écrite dans un rapport.

### Suite

```json
{
  "version": 1,
  "name": "speed",
  "warmup": 1,
  "repeat": 5,
  "cases": [
    {"id": "short", "kind": "speed", "prompt": "...", "max_tokens": 256, "temperature": 0, "seed": 1, "reasoning_effort": "none"},
    {"id": "long-4k", "kind": "speed", "prompt_fill": {"words": 3000, "seed": 7, "question": "..."}, "max_tokens": 128, "temperature": 0},
    {"id": "math-01", "kind": "quality", "prompt": "...", "max_tokens": 512, "temperature": 0,
     "check": {"type": "number", "expected": 42}}
  ]
}
```

`check.type` : `number` (dernier nombre de la réponse), `exact` (texte normalisé), `contains_all` (liste), `choice` (lettre A à D). `prompt_fill` fabrique un texte déterministe à partir de la graine ; le nombre réel de tokens vient toujours de `usage`.

### Rapport `report.json`

```json
{
  "version": 1, "label": "...", "suite": "speed", "suite_sha256": "...", "started": 0, "model": "...", "mode": "approx",
  "machine": {"cpu": "...", "logical_processors": 8, "ram_bytes": 0, "windows": "...", "gpus": ["..."]},
  "cases": [{
    "id": "short", "kind": "speed",
    "runs": [{"warmup": false, "ok": true, "error": null, "ttft_ms": 0.0, "total_ms": 0.0, "prompt_tokens": 0,
              "completion_tokens": 0, "client_decode_tps": 0.0, "server_decode_tps": null, "gap_p50_ms": 0.0,
              "gap_p99_ms": 0.0, "finish_reason": "stop", "output_sha256": "...", "output": "...", "passed": null,
              "metrics": {}}],
    "summary": {"runs": 5, "failed": 0, "decode_tps": {"median": 0.0, "min": 0.0, "max": 0.0, "mad": 0.0},
                "ttft_ms": {"median": 0.0, "min": 0.0, "max": 0.0, "mad": 0.0}, "deterministic": true, "passed": null}
  }]
}
```

`metrics` reprend tel quel le dernier `/metrics` lu pendant la génération, ou `null`.

### Protocole du serveur

### `POST /v1/chat/completions`

Requête : le sous-ensemble suivant de l'API OpenAI.

| Champ | Type | Règle |
|---|---|---|
| `model` | chaîne | Obligatoire ; doit être l'id renvoyé par `/v1/models`, sinon 404 `model_not_found` |
| `messages` | tableau | Obligatoire, non vide. `role` : `system`, `user` ou `assistant`. `content` : chaîne, ou tableau d'éléments `{"type":"text","text":"..."}` à concaténer. Un message `assistant` peut porter `reasoning_content` |
| `stream` | booléen | Faux par défaut |
| `stream_options.include_usage` | booléen | Ajoute un dernier morceau avec `usage` et `choices: []` |
| `temperature` | 0 à 2 | 1.0 par défaut ; 0 = glouton |
| `top_p` | ]0, 1] | 1.0 par défaut |
| `max_tokens` ou `max_completion_tokens` | entier ≥ 1 | Absent = limite du moteur |
| `stop` | chaîne, ou tableau de 1 à 4 chaînes | Le texte d'arrêt n'est pas renvoyé |
| `seed` | entier u64 | Optionnel |
| `reasoning_effort` | entier 1 à 100, ou `"none"`, `"low"` (50), `"high"` (75), `"max"` (100) | `"none"` désactive la réflexion ; `"high"` par défaut |
| `x_mode` | `"exact"`, `"performance"`, `"approx"` | Extension : mode d'inférence. Absent = mode par défaut du moteur |

`tools`, `functions`, une image, ou `n` différent de 1 : 400 `unsupported_parameter`, avec le nom du champ. Les autres champs inconnus sont ignorés.

Réponse sans flux : objet `chat.completion` standard (`id`, `object`, `created`, `model`, `choices[0].message` avec `role`, `content` et `reasoning_content` si présent, `finish_reason` = `stop` ou `length`, `usage`).

Réponse en flux : `Content-Type: text/event-stream`. Chaque événement est `data: <chat.completion.chunk>\n\n`. Premier morceau : `delta: {"role":"assistant"}`. Ensuite `delta.reasoning_content` ou `delta.content`. Dernier morceau : `delta: {}` avec `finish_reason`, suivi du morceau `usage` s'il est demandé. Puis `data: [DONE]\n\n`. Une erreur pendant le flux est envoyée comme `data: {"error": {...}}`, puis la connexion se ferme sans `[DONE]`.

### Autres routes

- `GET /v1/models` : liste OpenAI avec un seul modèle.
- `GET /health` : 200 `{"status":"ok"}`, ou 503 `{"status":"loading"}`.
- `GET /metrics` : l'objet JSON des mesures, ci-dessous.

Erreurs : `{"error":{"message":"...","type":"invalid_request_error | server_error | rate_limit_error","param":null,"code":"..."}}`.

### Mesures

```json
{
  "state": "loading | idle | prefill | decode | error",
  "mode": "exact | performance | approx",
  "ttft_ms": 0.0, "prefill_tps": 0.0, "decode_tps": 0.0, "average_tps": 0.0,
  "vram_used": 0, "vram_total": 0, "ram_used": 0, "ram_total": 0,
  "ssd_read_bytes_per_s": 0.0,
  "experts_vram": 0, "experts_ram": 0, "experts_loaded_from_ssd": 0,
  "cache_hit_rate": 0.0, "speculative_accept_rate": 0.0, "skipped_weight": 0.0,
  "cpu_percent": 0.0, "gpu_percent": 0.0,
  "context_tokens": 0, "context_max": 0
}
```

Tailles en octets, taux entre 0 et 1, pourcentages entre 0 et 100. `ttft_ms`, `prefill_tps`, `decode_tps` et `average_tps` concernent la dernière génération. `null` signifie « non mesuré », jamais 0.

## 4. Comportement

- Client HTTP écrit sur `std::net::TcpStream`, avec streaming. Il gère les corps `chunked` et les événements coupés n'importe où.
- `ttft_ms` : de l'envoi de la requête au premier texte non vide, réflexion comprise. `client_decode_tps` : `(tokens produits - 1) / (dernier texte - premier texte)`, avec les tokens de `usage`. Moins de 2 tokens ou pas de `usage` : non mesuré. Explique dans le README pourquoi plusieurs tokens peuvent arriver d'un coup, à cause de la spéculation.
- Les essais de chauffe sont gardés dans le rapport mais exclus des résumés. Les essais échoués sont comptés et visibles.
- Lit `/metrics` deux fois par seconde, sur une autre connexion.
- `deterministic` : tous les textes sont identiques à température 0.
- **Comparaison** : même suite obligatoire (même empreinte). Un écart n'est annoncé comme réel que s'il dépasse le bruit : décris ta règle, fondée sur la médiane et l'écart absolu médian. Pour la qualité : nombre de réponses justes, cas qui ont changé, et longueur du début commun entre les deux textes.
- **Document Markdown** : la machine, les conditions, un tableau par mode, les échecs, les limites de la mesure, et une ligne qui dit si 50 tokens/s ont été **mesurés** ou non, dans quel mode.
- La suite `quality.json` contient au moins 60 questions originales écrites par toi, à réponse vérifiable : calcul, logique, lecture d'un texte fourni, code à prévoir, connaissances stables, en français et en anglais. Vérifie chaque réponse attendue et donne la justification courte dans le champ `"note"` du cas. C'est un test de dégradation entre modes, pas un classement officiel : dis-le dans le rapport.
- Écriture atomique après chaque cas, pour ne rien perdre en cas de coupure.

## 5. Tests à livrer

1. Calculs sur des événements dont les heures sont connues, sans dormir : l'horloge est injectée.
2. Faux serveur : réponse normale, plusieurs tokens par événement, `usage` absent, erreur au milieu, coupure, serveur absent, 429.
3. Chaque type de `check`, avec des réponses justes, fausses et ambiguës.
4. Comparaison : écart réel, écart dans le bruit, suites différentes refusées.
5. Rapport : aller-retour, `null` affiché « non mesuré », clé d'API absente de tous les fichiers.
6. Toutes les questions de `quality.json` ont un identifiant unique et une réponse attendue valide.
