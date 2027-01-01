# Contrat de module : `ui`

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

Application Windows native pour converser avec un moteur local et suivre ses performances en direct. Fenêtre Win32, dessin par Direct2D et DirectWrite. **Interdits :** page web, WebView, Electron, moteur de jeu, framework d'interface. C'est un programme séparé du moteur ; les deux communiquent par HTTP sur la machine.

La carte graphique sert surtout au calcul du modèle. L'interface doit donc être presque gratuite : aucun dessin quand rien ne change, 30 images par seconde au plus pendant la génération. Objectifs : moins de 100 Mo de VRAM et 150 Mo de RAM.

## 2. Fichiers

```
rust/ui/Cargo.toml                   (paquet : eng-ui, exécutable eng-ui.exe)
rust/ui/README.md
rust/ui/app.manifest                 (DPI par écran v2, UTF-8, contrôles communs v6), intégré à la compilation
rust/ui/build.rs                     (sans dépendance ; passe le manifeste à l'éditeur de liens MSVC)
rust/ui/src/main.rs
rust/ui/src/lib.rs                   (toute la logique testable sans fenêtre)
rust/ui/src/*.rs
rust/ui/src/bin/mock_server.rs       (faux serveur pour les essais, annoncé comme tel)
rust/ui/tests/*.rs
```

Sépare nettement la logique (client HTTP, conversations, analyse du texte, état) du dessin.

## 3. Interface figée

Ligne de commande : `eng-ui.exe [--url http://127.0.0.1:8080] [--data-dir <dossier>]`. Seules les adresses locales sont acceptées pour `--url`. Dossier par défaut : `%APPDATA%\KrollEngine`. Clé d'API optionnelle lue dans la variable `ENG_API_KEY`, jamais écrite sur disque, envoyée comme `Authorization: Bearer <clé>`.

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

Le client HTTP est écrit sur `std::net::TcpStream`. Il gère `Content-Length`, `Transfer-Encoding: chunked`, une réponse terminée par la fermeture de la connexion, et les événements coupés n'importe où, y compris au milieu d'un caractère UTF-8. Il n'envoie pas d'en-tête `Origin`. Fermer la connexion annule la génération.

### Fichiers de données

`settings.json` :

```json
{"version":1,"mode":"approx","temperature":1.0,"top_p":1.0,"max_tokens":null,"reasoning_effort":75,"theme":"system","font_size":14,"window":{"x":0,"y":0,"w":1200,"h":800,"maximized":false}}
```

`conversations/<id>.json`, avec un `id` de 32 caractères hexadécimaux, des dates en secondes Unix et `role` parmi `system`, `user`, `assistant` :

```json
{"version":1,"id":"0123456789abcdef0123456789abcdef","title":"...","created":0,"updated":0,"messages":[{"role":"user","content":"...","reasoning":null,"mode":"approx","stopped":false}]}
```

Écriture atomique (fichier temporaire, vidage sur disque, puis remplacement). Un fichier illisible est ignoré et signalé, jamais effacé. Une version plus récente que 1 est laissée intacte. L'`id` est vérifié avant d'en faire un nom de fichier.

## 4. Fonctions

**Fenêtre principale**, trois zones :
- À gauche, les conversations : nouvelle, renommer, supprimer avec confirmation, recherche dans les titres et le texte.
- Au centre, l'échange : messages, zone de saisie de plusieurs lignes, Envoyer, Arrêter, Régénérer la dernière réponse. Entrée envoie, Maj+Entrée va à la ligne, Échap arrête.
- À droite, un panneau repliable avec toutes les mesures de `/metrics`, lues deux fois par seconde, et une courbe des 2 dernières minutes de `decode_tps`. Une valeur `null` s'affiche « non mesuré ». Le mode approximatif est toujours signalé comme « avec perte de qualité ».

**Réglages :** mode (exact, performance, approximatif), température, `top_p`, limite de tokens, effort de réflexion, thème clair, sombre ou système, taille du texte.

**Affichage des réponses :** paragraphes, titres, gras, italique, listes, code en ligne et blocs de code à chasse fixe avec un bouton Copier. Le reste du Markdown s'affiche tel quel. La réflexion est repliée au-dessus de la réponse. Texte sélectionnable à la souris et au clavier, Ctrl+C.

**Diagnostic :** une vue avec l'état du serveur, l'adresse, les dernières erreurs et les mesures brutes, plus un bouton pour copier un rapport **sans** le texte des conversations.

**Moteur absent :** l'application reste utilisable, affiche « Moteur non joignable », et réessaie toutes les 2 secondes sans bloquer.

## 5. Règles techniques

- Aucun accès réseau ou disque dans le thread de la fenêtre. Les threads de travail lui envoient des messages (`PostMessageW`) ; les tokens reçus entre deux images sont regroupés.
- Conversation de 100 000 tokens : ne mettre en page que ce qui est visible, garder les mises en page terminées, défilement fluide. Pendant le flux, ne recalculer que le dernier bloc. Le défilement suit la réponse seulement si l'utilisateur est déjà en bas.
- Saisie correcte : accents, touches mortes, IME, émojis, presse-papiers Unicode, annuler et rétablir.
- DPI par écran et changement d'écran, perte du périphérique Direct2D (`D2DERR_RECREATE_TARGET`), bureau à distance, contraste élevé, navigation au clavier avec focus visible.
- Textes de l'interface en français, tous réunis dans un seul fichier source.
- Aucune télémétrie, aucune connexion vers l'extérieur. Les liens ne s'ouvrent qu'après un clic, et seulement en `http` ou `https`.

## 6. Tests à livrer

Automatisés, sans fenêtre :
1. Flux d'événements coupé à chaque position d'octet possible : toujours le même résultat.
2. Réponses en morceaux, erreurs HTTP, erreur pendant le flux, coupure sans `[DONE]`, serveur absent.
3. Conversations : aller-retour, fichier corrompu, version future, identifiant dangereux (`..\`), écriture interrompue.
4. Analyse du texte : chaque élément, blocs de code non fermés pendant le flux, 10 000 entrées aléatoires sans panique.
5. Le texte reçu petit à petit donne le même affichage final que le texte reçu d'un coup.
6. État : envoyer, arrêter, régénérer, changer de conversation pendant une génération.

Manuels, à décrire pas à pas dans le README, avec `mock_server` : saisie accentuée, sélection et copie, changement de DPI, longue conversation, utilisation du processeur au repos (visée : 0 %).
