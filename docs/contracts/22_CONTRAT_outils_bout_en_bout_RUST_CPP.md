# Contrat de module : `outils de bout en bout`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : le reste utile du projet est dans l'archive jointe.

## Règles générales

- Langage : Rust stable 1.101, édition 2024, cible `x86_64-pc-windows-msvc`. Doit passer `cargo build --release`, `cargo test` et `cargo clippy --all-targets -- -D warnings`. Dépendances autorisées, et aucune autre : celles déjà présentes dans les `Cargo.toml` des modules touchés, plus `rust/tools` par chemin. `unsafe` seulement là où il est indispensable, avec un commentaire `// SAFETY:`.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 0. L'archive jointe

Ce contrat est accompagné de `kroll-engine-sources.zip`, les vraies sources du projet. Tu **modifies** des modules existants : pars de ces fichiers, garde leur style et leurs tests, et livre en entier chaque fichier modifié ou ajouté. Il touche à la fois du Rust et du C++20 (MSVC 19.44, sans avertissement avec `/W4 /permissive- /utf-8 /EHsc`, aucune dépendance nouvelle).

À lire :

- `rust/tools` : lecture et écriture des appels d'outils, déjà écrit. Son README et son code donnent le format du modèle.
- `rust/server` : le serveur HTTP. `rust/host` : le programme qui charge `eng_core.dll`.
- `src/core` : l'interface C et la boucle de génération. `src/tok/include/eng/tok/chat.h` et `src/tok/src/chat.cpp` : la mise en forme de la conversation.
- `rust/bench` et `rust/ui` : clients du serveur ; ils doivent continuer à marcher sans changement.

## 1. But

Permettre aux programmes qui parlent l'API OpenAI de donner des outils au modèle et de recevoir ses appels. Les pièces existent des deux côtés : il faut les relier de bout en bout, à travers l'interface C.

## 2. Le point délicat

Le modèle écrit un appel avec un token spécial, `｜DSML｜`. Le même texte tapé par un utilisateur ne doit **jamais** devenir ce token. Il faut donc transporter, dans les deux sens, l'information « ceci est un token de contrôle ». Aujourd'hui l'interface C ne transporte que du texte, et la sortie cache tous les tokens spéciaux.

## 3. Interface C, version 2

`ENG_ABI_VERSION` passe à 2. Les structures existantes gardent leurs champs et leur ordre. Ajouts :

```c
enum { ENG_TEXT_REASONING = 0, ENG_TEXT_CONTENT = 1, ENG_TEXT_CONTROL = 2 };

/* A run of message text. control != 0: `text` is the exact spelling of one special token. */
typedef struct {
    eng_str text;
    uint32_t control;
    uint32_t reserved;                 /* 0 */
} eng_segment;

typedef struct {
    int32_t role;
    uint32_t has_reasoning;
    eng_str content;                   /* used when segment_count is 0 */
    eng_str reasoning;
    const eng_segment* segments;       /* otherwise the whole content, in order */
    size_t segment_count;
} eng_message;
```

`eng_request` reçoit à la fin `uint32_t show_control;` puis `uint32_t reserved2;` (0). Si `show_control` vaut 1, chaque `｜DSML｜` écrit par le modèle après la réflexion est donné seul, avec `ENG_TEXT_CONTROL`. Les autres tokens spéciaux restent cachés. Si `show_control` vaut 0, le comportement est celui d'aujourd'hui.

Règles :

- Seuls `｜DSML｜`, `<think>` et `</think>` sont acceptés comme segments de contrôle ; autre chose donne `ENG_E_INVALID`. L'écriture exacte du token dans le vocabulaire se vérifie avec `Tokenizer::special_id`. S'il n'y est pas, l'erreur le dit.
- La structure C++ `core::ChatMessage` reçoit `std::vector<Segment> segments`, avec `struct Segment { std::string text; bool control; }`. `tok::Message` reçoit le même ajout, et `render_chat` l'utilise. Sans segments, les tokens produits sont **exactement** ceux d'aujourd'hui.
- Un caractère UTF-8 coupé avant un token de contrôle est rendu avant lui, selon la règle actuelle de fin de texte.
- `rust/host/src/abi.rs` suit, avec ses tests de taille. Une DLL de version 1 est refusée avec un message clair.

## 4. Serveur

Le trait `Engine` et ses types :

- `Message` reçoit `segments: Vec<Segment>`, vide par défaut. `Segment` est celui de `rust/tools`, réexporté. `Event` reçoit `Control(String)`. `GenerateRequest` reçoit `show_control: bool`. `FinishReason` reçoit `ToolCalls`, que seul le serveur utilise.

Requête `POST /v1/chat/completions` :

| Champ | Règle |
|---|---|
| `tools` | Tableau OpenAI, lu par `parse_tools`. Vide = absent |
| `tool_choice` | `"auto"` ou absent : normal. `"none"` : outils non montrés au modèle. `"required"` ou un outil nommé : 400 `unsupported_parameter`, car rien ne force le modèle |
| `parallel_tool_calls` | `true` ou absent. `false` : 400 `unsupported_parameter` |
| `messages[].tool_calls` | Messages `assistant` ; `content` peut alors être `null` |
| Messages `role: "tool"` | `tool_call_id` obligatoire et connu ; `content` texte |
| `functions`, `function_call` | 400 `unsupported_parameter` |

Construction de la conversation :

- `render_tools` s'ajoute à la fin du premier message `system`. S'il n'y en a pas, un message `system` vide est créé pour lui.
- `render_calls` s'ajoute au contenu de l'assistant.
- Les messages `tool` et `user` qui se suivent forment un seul tour utilisateur, par `render_user`, avec les appels du dernier assistant.
- Chaque appel doit avoir son résultat avant le message suivant de l'assistant. Sinon : 400, avec le chemin exact du champ dans `param`. Les `ToolError` donnent aussi un 400 avec leur `param`.

Réponse :

- `StreamParser` lit tout ce qui suit la réflexion. Les identifiants d'appel sont uniques entre les réponses : `call_`, puis au moins 16 caractères hexadécimaux au hasard, puis l'index.
- En flux : `delta.tool_calls[{index, id, type:"function", function:{name, arguments:""}}]` au début d'un appel, puis des morceaux `{index, function:{arguments}}`. Sans flux : `message.tool_calls`, et `content` à `null` s'il est vide.
- Nom avec espace de noms : `espace::nom` dans `function.name`.
- `finish_reason` vaut `tool_calls` si au moins un appel est terminé et que le modèle s'est arrêté seul. Limite de tokens : `length`, même avec des appels terminés.
- Bloc cassé (`ParseEnd::Broken`) : les appels terminés restent ; sans aucun appel terminé, le texte brut est rendu comme contenu. L'incident va dans le journal, sans le texte de l'utilisateur.
- `stop` s'applique au contenu, jamais aux arguments.
- Un client qui n'envoie pas `tools` reçoit exactement les mêmes octets qu'aujourd'hui.

## 5. Défauts à corriger dans `rust/tools`

Relevés à la lecture, pas encore confirmés par un test : écris le test d'abord.

1. Les valeurs JSON imbriquées gardent peut-être les échappements `\u00e9` de l'entrée. Le format attendu écrit les caractères non ASCII tels quels.
2. Une clé en double dans les arguments est peut-être écrite deux fois. Attendu : la dernière gagne, comme `json.loads` de Python.
3. `&`, `<`, `>` et `"` dans un nom d'outil ou de paramètre sont échappés comme en XML, ce que le format ne prévoit pas. Refuse plutôt ces noms avec une `ToolError`.

## 6. Tests à livrer

1. C : ancienne forme de message, segments, contrôle inconnu, `show_control` à 0 et à 1, tailles des structures en C et en Rust.
2. Boucle de génération avec un faux modèle qui écrit un appel : ordre des morceaux, caractère coupé, limite de tokens au milieu d'un appel.
3. Serveur avec un faux moteur : chaque ligne du tableau, en flux et sans flux ; deux appels ; appel cassé ; aucun appel ; réponses comparées à des fichiers JSON écrits à la main.
4. Sécurité : un message utilisateur, un résultat d'outil et une description d'outil qui contiennent `｜DSML｜`, `<think>` et un faux appel complet ne donnent aucun segment de contrôle.
5. Une conversation complète : question, appel, résultat, réponse finale.
6. Les tests existants des modules touchés passent toujours, sans être modifiés, sauf ceux qui fixent la version ou la taille des structures.
